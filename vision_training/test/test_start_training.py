#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for vision_training/start_training.py (Colab REST API & Jupyter proxy)."""

from __future__ import annotations

import ast
import base64
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import struct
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

from vision_training import start_training


def _build_minimal_png_bytes() -> bytes:
    """Return minimal valid 1x1 PNG bytes without external imaging libraries."""
    return (
        b"\x89PNG\r\n\x1a\n"
        b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
        b"\x00\x00\x00\x0cIDATx\x9cc```\x00\x00\x00\x04\x00\x01\xf6\x178U"
        b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _ws_recv_exact(sock: socket.socket, n: int, buf: bytearray) -> bytes:
    while len(buf) < n:
        chunk = sock.recv(4096)
        if not chunk:
            raise EOFError("Unexpected EOF on loopback WebSocket socket")
        buf.extend(chunk)
    out = bytes(buf[:n])
    del buf[:n]
    return out


def _ws_read_client_frame(sock: socket.socket, buf: bytearray) -> tuple[int, bytes]:
    b1, b2 = _ws_recv_exact(sock, 2, buf)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _ws_recv_exact(sock, 2, buf))[0]
    elif length == 127:
        length = struct.unpack("!Q", _ws_recv_exact(sock, 8, buf))[0]
    mask_key = _ws_recv_exact(sock, 4, buf) if masked else None
    payload = _ws_recv_exact(sock, length, buf) if length else b""
    if mask_key is not None:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def _ws_send_server_frame(sock: socket.socket, opcode: int, payload: bytes, fin: bool = True) -> None:
    b1 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    header = bytearray([b1])
    if length < 126:
        header.append(length)
    elif length < 65536:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    sock.sendall(bytes(header) + payload)


class _LoopbackKernelWsServer:
    """In-process RFC 6455 WebSocket server simulating Jupyter /api/kernels/<id>/channels."""

    def __init__(
        self,
        expected_token: str,
        *,
        fail_execution: bool = False,
        fail_on_substring: str | None = None,
        stdout_text: str = "Training epoch 1/1\n",
        event_log: list[tuple[str, str]] | None = None,
    ) -> None:
        self.expected_token = expected_token
        self.fail_execution = fail_execution
        self.fail_on_substring = fail_on_substring
        self.stdout_text = stdout_text
        self.event_log = event_log
        self.received_headers: dict[str, str] = {}
        self.received_code: str = ""
        self.received_codes: list[str] = []
        self.pong_payloads: list[bytes] = []

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(4)
        self.port = int(self._srv.getsockname()[1])
        self._stop = False
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def _serve_loop(self) -> None:
        self._srv.settimeout(0.5)
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._handle_client(conn)

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5.0)
            buf = bytearray()
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf.extend(chunk)
            sep = buf.index(b"\r\n\r\n")
            raw_headers = bytes(buf[:sep]).decode("iso-8859-1")
            del buf[: sep + 4]

            lines = raw_headers.split("\r\n")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            self.received_headers = headers

            if headers.get("x-colab-runtime-proxy-token") != self.expected_token:
                conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                return

            ws_key = headers.get("sec-websocket-key", "")
            accept = base64.b64encode(
                hashlib.sha1((ws_key + start_training._WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            )
            conn.sendall(resp.encode("ascii"))

            opcode, payload = _ws_read_client_frame(conn, buf)
            if opcode != 0x1:
                return
            req_msg = json.loads(payload.decode("utf-8"))
            msg_id = req_msg["header"]["msg_id"]
            self.received_code = req_msg["content"]["code"]
            self.received_codes.append(self.received_code)
            if self.event_log is not None:
                kind = "cleanup" if "_cleanup_content_root" in self.received_code else "train"
                self.event_log.append(("EXEC", kind))

            # 1) Send a PING to verify client automatically replies with PONG
            _ws_send_server_frame(conn, 0x9, b"hb")
            pong_op, pong_payload = _ws_read_client_frame(conn, buf)
            if pong_op == 0xA:
                self.pong_payloads.append(pong_payload)

            # 2) Send fragmented stream message (fin=0 then fin=1 continuation)
            stream_msg = json.dumps(
                {
                    "header": {"msg_id": "srv-1", "msg_type": "stream"},
                    "parent_header": {"msg_id": msg_id},
                    "content": {"name": "stdout", "text": self.stdout_text},
                }
            ).encode("utf-8")
            mid = max(1, len(stream_msg) // 2)
            _ws_send_server_frame(conn, 0x1, stream_msg[:mid], fin=False)
            _ws_send_server_frame(conn, 0x0, stream_msg[mid:], fin=True)

            # 3) Send execute_reply (or error) and idle status
            should_fail = self.fail_execution and (
                self.fail_on_substring is None or self.fail_on_substring in self.received_code
            )
            if should_fail:
                err_msg = json.dumps(
                    {
                        "header": {"msg_id": "srv-2", "msg_type": "error"},
                        "parent_header": {"msg_id": msg_id},
                        "content": {
                            "ename": "RuntimeError",
                            "evalue": "boom",
                            "traceback": ["Traceback: boom"],
                        },
                    }
                ).encode("utf-8")
                _ws_send_server_frame(conn, 0x1, err_msg, fin=True)
            else:
                reply_msg = json.dumps(
                    {
                        "header": {"msg_id": "srv-2", "msg_type": "execute_reply"},
                        "parent_header": {"msg_id": msg_id},
                        "content": {"status": "ok"},
                    }
                ).encode("utf-8")
                _ws_send_server_frame(conn, 0x1, reply_msg, fin=True)

                idle_msg = json.dumps(
                    {
                        "header": {"msg_id": "srv-3", "msg_type": "status"},
                        "parent_header": {"msg_id": msg_id},
                        "content": {"execution_state": "idle"},
                    }
                ).encode("utf-8")
                _ws_send_server_frame(conn, 0x1, idle_msg, fin=True)

            # Drain optional CLOSE frame from client
            try:
                _ws_read_client_frame(conn, buf)
            except Exception:
                pass

    def close(self) -> None:
        self._stop = True
        try:
            self._srv.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


class _BlockingKernelWsServer:
    """Loopback kernel WebSocket that streams one line then blocks until the client hangs up.

    Simulates a long-running remote training cell so local ``cancel_event`` handling can be
    verified. Each connection is served on its own thread.
    """

    def __init__(self, expected_token: str, *, first_text: str = "Epoch 1/5 started\n") -> None:
        self.expected_token = expected_token
        self.first_text = first_text
        self.connections = 0
        self.received_codes: list[str] = []
        self.execution_started = threading.Event()
        self.client_disconnected = threading.Event()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self.port = int(self._srv.getsockname()[1])
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connections += 1
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5.0)
            buf = bytearray()
            try:
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(4096)
                    if not chunk:
                        return
                    buf.extend(chunk)
            except OSError:
                return
            sep = buf.index(b"\r\n\r\n")
            raw_headers = bytes(buf[:sep]).decode("iso-8859-1")
            del buf[: sep + 4]
            headers: dict[str, str] = {}
            for line in raw_headers.split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            if headers.get("x-colab-runtime-proxy-token") != self.expected_token:
                conn.sendall(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                return
            accept = base64.b64encode(
                hashlib.sha1(
                    (headers.get("sec-websocket-key", "") + start_training._WS_GUID).encode("ascii")
                ).digest()
            ).decode("ascii")
            conn.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                ).encode("ascii")
            )
            try:
                opcode, payload = _ws_read_client_frame(conn, buf)
            except (EOFError, OSError):
                self.client_disconnected.set()
                return
            if opcode != 0x1:
                self.client_disconnected.set()
                return
            req_msg = json.loads(payload.decode("utf-8"))
            msg_id = req_msg["header"]["msg_id"]
            self.received_codes.append(req_msg["content"]["code"])
            _ws_send_server_frame(
                conn,
                0x1,
                json.dumps(
                    {
                        "header": {"msg_id": "srv-busy", "msg_type": "status"},
                        "parent_header": {"msg_id": msg_id},
                        "content": {"execution_state": "busy"},
                    }
                ).encode("utf-8"),
            )
            _ws_send_server_frame(
                conn,
                0x1,
                json.dumps(
                    {
                        "header": {"msg_id": "srv-stream", "msg_type": "stream"},
                        "parent_header": {"msg_id": msg_id},
                        "content": {"name": "stdout", "text": self.first_text},
                    }
                ).encode("utf-8"),
            )
            self.execution_started.set()
            # Block (never send execute_reply/idle) until the client closes the socket.
            conn.settimeout(0.1)
            while not self._stop.is_set():
                try:
                    opcode, _ = _ws_read_client_frame(conn, buf)
                except socket.timeout:
                    continue
                except (EOFError, OSError):
                    break
                if opcode == 0x8:
                    break
            self.client_disconnected.set()

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


class _MockColabState:
    """Shared state for local HTTP mock mimicking Colab REST + Jupyter proxy."""

    def __init__(self, ws_port: int, *, initial_token: str = "proxy-tok-1") -> None:
        self.ws_port = ws_port
        self.proxy_token = initial_token
        self.refreshed_token = "proxy-tok-2"
        self.calls: list[tuple[str, str, dict[str, str]]] = []
        self.event_log: list[tuple[str, str]] = []
        self.created_runtimes: list[str] = []
        self.created_runtime_bodies: list[dict] = []
        self.deleted_runtimes: list[str] = []
        self.deleted_sessions: list[str] = []
        self.upload_chunks: dict[str, list[tuple[int | None, bytes]]] = {}
        self.assembled_files: dict[str, bytes] = {}
        self.op_polls = 0
        self.use_files_endpoint = True
        self.require_token_refresh_once = False
        self.force_401_for_tokens: set[str] = set()
        self.create_runtime_responses: list[tuple[int, dict]] = []
        self.op_outcomes: list[dict] = []
        self.op_counter = 0
        self.listed_runtimes: list[dict] | None = None
        self.runtime_details: dict[str, dict] = {}
        # Jupyter sessions/kernels listing & interrupt endpoints
        self.sessions_payload: object = []
        self.kernels_payload: object = []
        self.raw_get_overrides: dict[str, bytes] = {}
        self.interrupted_kernels: list[str] = []
        self.interrupt_failures: dict[str, int] = {}
        self.specs_payload = [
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
                "key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
                "eligible": False,
            },
        ]
        # Build a sample mahjong_cnn_outputs.zip stored remotely
        out_buf = io.BytesIO()
        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("outputs/labels.json", json.dumps({"tile_classes": ["1m"]}))
            zf.writestr("outputs/tile_cnn.onnx", b"FAKE_ONNX_MODEL")
        self.assembled_files["content/mahjong_cnn_outputs.zip"] = out_buf.getvalue()


def _make_mock_colab_server(state: _MockColabState) -> ThreadingHTTPServer:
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
            state.calls.append(("GET", parsed.path, hdrs))

            if parsed.path.startswith("/v1"):
                auth_hdr = hdrs.get("authorization", "")
                if auth_hdr.startswith("Bearer ") and auth_hdr[7:] in state.force_401_for_tokens:
                    self._send_json(401, {"error": {"code": 401, "message": "invalid credentials"}})
                    return

            if parsed.path == "/v1beta/subscription":
                self._send_json(200, {"name": "subscription", "subscriptionTier": "SUBSCRIPTION_TIER_PRO"})
                return

            if parsed.path == "/v1beta/runtimespecs":
                page = (qs.get("pageToken") or [""])[0]
                if not page:
                    self._send_json(
                        200,
                        {"runtimeSpecs": state.specs_payload[:2], "nextPageToken": "page2"},
                    )
                else:
                    self._send_json(200, {"runtimeSpecs": state.specs_payload[2:]})
                return

            if parsed.path == "/v1beta/runtimes":
                if state.listed_runtimes is not None:
                    self._send_json(200, {"runtimes": state.listed_runtimes})
                    return
                self._send_json(
                    200,
                    {
                        "runtimes": [
                            {
                                "name": "runtimes/rt-existing",
                                "connectionInfo": {
                                    "url": f"http://127.0.0.1:{state.ws_port}",
                                    "token": state.proxy_token,
                                    "expireTime": (
                                        datetime.now(timezone.utc) + timedelta(hours=1)
                                    ).isoformat().replace("+00:00", "Z"),
                                },
                            }
                        ]
                    },
                )
                return

            if parsed.path.startswith("/v1beta/runtimes/"):
                rt_name = parsed.path[len("/v1beta/") :]
                tok = state.refreshed_token if state.require_token_refresh_once else state.proxy_token
                state.proxy_token = tok
                payload: dict = {
                    "name": rt_name,
                    "connectionInfo": {
                        "url": f"http://127.0.0.1:{self.server.server_port}",
                        "proxyWsUrl": f"ws://127.0.0.1:{state.ws_port}",
                        "token": tok,
                        "expireTime": (
                            datetime.now(timezone.utc) + timedelta(hours=1)
                        ).isoformat().replace("+00:00", "Z"),
                    },
                }
                override = state.runtime_details.get(rt_name)
                if isinstance(override, dict):
                    payload.update(override)
                    if override.get("_omit_connection_info"):
                        payload.pop("connectionInfo", None)
                        payload.pop("_omit_connection_info", None)
                self._send_json(200, payload)
                return

            if parsed.path == "/v1/operations/op-123:wait":
                state.op_polls += 1
                if state.op_polls == 1:
                    self._send_json(200, {"name": "operations/op-123", "done": False})
                else:
                    self._send_json(
                        200,
                        {
                            "name": "operations/op-123",
                            "done": True,
                            "response": {
                                "name": "runtimes/rt-created",
                                "connectionInfo": {
                                    "url": f"http://127.0.0.1:{self.server.server_port}",
                                    "token": state.proxy_token,
                                    "expireTime": (
                                        datetime.now(timezone.utc) + timedelta(hours=1)
                                    ).isoformat().replace("+00:00", "Z"),
                                },
                            },
                        },
                    )
                return

            if parsed.path == "/v1/operations/op-nowait:wait":
                self._send_json(405, {"error": {"code": 405, "message": "wait unsupported"}})
                return

            if parsed.path == "/v1/operations/op-nowait":
                self._send_json(
                    200,
                    {
                        "name": "operations/op-nowait",
                        "done": True,
                        "response": {"name": "runtimes/rt-nowait"},
                    },
                )
                return

            if parsed.path.startswith("/v1/operations/op-custom-") and parsed.path.endswith(":wait"):
                op_name = parsed.path[len("/v1/") : -len(":wait")]
                outcome = state.op_outcomes.pop(0) if state.op_outcomes else {}
                if "error" in outcome:
                    self._send_json(200, {"name": op_name, "done": True, "error": outcome["error"]})
                else:
                    state.created_runtimes.append("runtimes/rt-created")
                    self._send_json(
                        200,
                        {
                            "name": op_name,
                            "done": True,
                            "response": {
                                "name": "runtimes/rt-created",
                                "connectionInfo": {
                                    "url": f"http://127.0.0.1:{self.server.server_port}",
                                    "token": state.proxy_token,
                                    "expireTime": (
                                        datetime.now(timezone.utc) + timedelta(hours=1)
                                    ).isoformat().replace("+00:00", "Z"),
                                },
                            },
                        },
                    )
                return

            # Jupyter proxy endpoints require X-Colab-Runtime-Proxy-Token
            if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                self._send_json(401, {"error": {"message": "proxy token expired"}})
                return
            if state.require_token_refresh_once and hdrs.get("x-colab-runtime-proxy-token") == "proxy-tok-1":
                self._send_json(401, {"error": {"message": "force refresh"}})
                return

            if parsed.path in state.raw_get_overrides:
                raw_override = state.raw_get_overrides[parsed.path]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_override)))
                self.end_headers()
                if raw_override:
                    self.wfile.write(raw_override)
                return

            if parsed.path == "/api/sessions":
                self._send_json(200, state.sessions_payload)  # type: ignore[arg-type]
                return

            if parsed.path == "/api/kernels":
                self._send_json(200, state.kernels_payload)  # type: ignore[arg-type]
                return

            if parsed.path == "/api/contents":
                self._send_json(
                    200,
                    {"type": "directory", "content": [{"name": "content", "type": "directory"}]},
                )
                return

            if parsed.path.startswith("/files/"):
                rel = parsed.path[len("/files/") :]
                if not state.use_files_endpoint or rel not in state.assembled_files:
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
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            body = self._read_body()
            state.calls.append(("POST", parsed.path, hdrs))

            if parsed.path == "/oauth2/token":
                self._send_json(200, {"access_token": "refreshed-oauth-tok", "expires_in": 3600})
                return

            if parsed.path.startswith("/v1"):
                auth_hdr = hdrs.get("authorization", "")
                if auth_hdr.startswith("Bearer ") and auth_hdr[7:] in state.force_401_for_tokens:
                    self._send_json(401, {"error": {"code": 401, "message": "invalid credentials"}})
                    return

            if parsed.path == "/v1beta/runtimes":
                if body:
                    state.created_runtime_bodies.append(json.loads(body.decode("utf-8")))
                if state.create_runtime_responses:
                    code, resp_obj = state.create_runtime_responses.pop(0)
                    if code == 200 and "response" in resp_obj:
                        state.created_runtimes.append("runtimes/rt-created")
                    self._send_json(code, resp_obj)
                    return
                if state.op_outcomes:
                    state.op_counter += 1
                    self._send_json(200, {"name": f"operations/op-custom-{state.op_counter}", "done": False})
                    return
                state.created_runtimes.append("runtimes/rt-created")
                self._send_json(200, {"name": "operations/op-123", "done": False})
                return

            if parsed.path == "/api/sessions":
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                state.event_log.append(("SESSION", "create"))
                self._send_json(
                    200,
                    {
                        "id": "sess-1",
                        "kernel": {"id": "kern-1"},
                        "req": json.loads(body.decode("utf-8")),
                    },
                )
                return

            if parsed.path.startswith("/api/kernels/") and parsed.path.endswith("/interrupt"):
                if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                    self._send_json(401, {"error": {"message": "unauthorized"}})
                    return
                kernel_id = parsed.path[len("/api/kernels/") : -len("/interrupt")]
                if kernel_id in state.interrupt_failures:
                    code = state.interrupt_failures[kernel_id]
                    self._send_json(code, {"error": {"message": f"kernel {kernel_id} unavailable"}})
                    return
                state.interrupted_kernels.append(kernel_id)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            self._send_json(404, {"error": {"message": f"Unhandled POST {parsed.path}"}})

        def do_PUT(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            body = json.loads(self._read_body().decode("utf-8"))
            state.calls.append(("PUT", parsed.path, hdrs))

            if hdrs.get("x-colab-runtime-proxy-token") != state.proxy_token:
                self._send_json(401, {"error": {"message": "unauthorized"}})
                return

            if parsed.path.startswith("/api/contents/"):
                rel = parsed.path[len("/api/contents/") :]
                raw = base64.b64decode(body["content"])
                chunk = body.get("chunk")
                entries = state.upload_chunks.setdefault(rel, [])
                entries.append((chunk, raw))
                if chunk is None or chunk == -1:
                    state.assembled_files[rel] = b"".join(part for _, part in entries)
                    state.event_log.append(("UPLOAD", rel))
                self._send_json(200, {"path": rel, "type": "file"})
                return

            self._send_json(404, {"error": {"message": f"Unhandled PUT {parsed.path}"}})

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            state.calls.append(("DELETE", parsed.path, hdrs))

            if parsed.path.startswith("/v1beta/runtimes/"):
                state.deleted_runtimes.append(parsed.path[len("/v1beta/") :])
                self._send_json(200, {})
                return

            if parsed.path.startswith("/api/sessions/"):
                state.deleted_sessions.append(parsed.path[len("/api/sessions/") :])
                self._send_json(204, {})
                return

            self._send_json(404, {"error": {"message": f"Unhandled DELETE {parsed.path}"}})

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


class TestColabRestApiLauncher(unittest.TestCase):
    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            },
            clear=False,
        )
        self._env_patch.start()

    def tearDown(self) -> None:
        self._env_patch.stop()

    def test_start_training_ps1_is_deleted(self) -> None:
        self.assertFalse((VISION_DIR / "start_training.ps1").exists())

    def test_package_only_with_synthetic_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data_set"
            (data_dir / "1m").mkdir(parents=True)
            (data_dir / "bad").mkdir(parents=True)
            (data_dir / "1m" / "tile_001.png").write_bytes(_build_minimal_png_bytes())
            (data_dir / "bad" / "bg_001.png").write_bytes(_build_minimal_png_bytes())
            build_dir = tmp / "build"

            rc = start_training.main(
                [
                    "--package-only",
                    "--config",
                    "vision_training/configs/gpu_100epochs.json",
                    "--stage",
                    "tile",
                    "--data-dir",
                    str(data_dir),
                    "--build-dir",
                    str(build_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                sorted(p.name for p in build_dir.iterdir()),
                ["colab_train_cnn.ipynb", "data_set.zip", "mahjong_cnn_bundle.zip"],
            )
            bundle = build_dir / "mahjong_cnn_bundle.zip"
            dataset_zip = build_dir / "data_set.zip"
            nb_path = build_dir / "colab_train_cnn.ipynb"
            self.assertTrue(bundle.is_file())
            self.assertTrue(dataset_zip.is_file())
            self.assertTrue(nb_path.is_file())

            with zipfile.ZipFile(bundle, "r") as zf:
                names = set(zf.namelist())
            self.assertNotIn("mahjongsoul_advisor.py", names)
            self.assertNotIn("vision_training/infer_screenshot.py", names)
            self.assertNotIn("sample_screenshots/sample_game.png", names)
            self.assertIn("vision_training/train_cnn.py", names)
            self.assertIn("vision_training/test/test_cnn_pipeline.py", names)
            self.assertIn("vision_training/configs/gpu_100epochs.json", names)
            self.assertIn("vision_training/configs/tpu_100epochs.json", names)
            self.assertTrue(any(n.startswith("vision_training/cnn/") and n.endswith(".py") for n in names))
            # Zero dataset images inside the code bundle
            self.assertFalse(any(n.startswith("vision_training/data_set/") for n in names))
            self.assertNotIn("1m/tile_001.png", names)
            self.assertNotIn("bad/bg_001.png", names)

            with zipfile.ZipFile(dataset_zip, "r") as dzf:
                ds_names = set(dzf.namelist())
            self.assertEqual(ds_names, {"1m/tile_001.png", "bad/bg_001.png"})

            patched_nb = json.loads(nb_path.read_text(encoding="utf-8"))
            code_blob = "\n".join(
                "".join(c.get("source", []))
                for c in patched_nb.get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn('TRAIN_CONFIG = "vision_training/configs/gpu_100epochs.json"', code_blob)
            self.assertIn('STAGE = "tile"', code_blob)

            # Empty / placeholder-only dataset dir still emits all 3 files cleanly with a valid empty data_set.zip
            empty_data = tmp / "empty_data"
            empty_data.mkdir()
            (empty_data / ".gitkeep").write_text("", encoding="utf-8")
            (empty_data / "__MACOSX").mkdir()
            (empty_data / "__MACOSX" / "junk.png").write_bytes(_build_minimal_png_bytes())
            empty_build = tmp / "empty_build"
            out_buf = io.StringIO()
            with mock.patch.object(sys, "stdout", out_buf):
                rc_empty = start_training.main(
                    [
                        "--package-only",
                        "--config",
                        "vision_training/configs/gpu_100epochs.json",
                        "--stage",
                        "tile",
                        "--data-dir",
                        str(empty_data),
                        "--build-dir",
                        str(empty_build),
                    ]
                )
            self.assertEqual(rc_empty, 0)
            self.assertEqual(
                sorted(p.name for p in empty_build.iterdir()),
                ["colab_train_cnn.ipynb", "data_set.zip", "mahjong_cnn_bundle.zip"],
            )
            empty_ds_zip = empty_build / "data_set.zip"
            self.assertTrue(zipfile.is_zipfile(empty_ds_zip))
            with zipfile.ZipFile(empty_ds_zip, "r") as dzf:
                self.assertEqual(dzf.namelist(), [])
            self.assertIn("0 dataset files", out_buf.getvalue())

            # Nested tile/<class>/ layout alongside table/ packages ENTIRE data_set/ even when --stage tile
            nested_data = tmp / "nested_data_set"
            (nested_data / "tile" / "1m").mkdir(parents=True)
            (nested_data / "tile" / "bad").mkdir(parents=True)
            (nested_data / "table").mkdir(parents=True)
            (nested_data / ".gitkeep").write_text("", encoding="utf-8")
            (nested_data / "tile" / "1m" / "tile_001.png").write_bytes(_build_minimal_png_bytes())
            (nested_data / "tile" / "bad" / "bg_001.png").write_bytes(_build_minimal_png_bytes())
            (nested_data / "table" / "frame_raw.png").write_bytes(_build_minimal_png_bytes())
            (nested_data / "table" / "frame_boxes.txt").write_text("10x10\n", encoding="utf-8")
            nested_build = tmp / "nested_build"
            nested_out = io.StringIO()
            with mock.patch.object(sys, "stdout", nested_out):
                rc_nested = start_training.main(
                    [
                        "--package-only",
                        "--config",
                        "vision_training/configs/gpu_100epochs.json",
                        "--stage",
                        "tile",
                        "--data-dir",
                        str(nested_data),
                        "--build-dir",
                        str(nested_build),
                    ]
                )
            self.assertEqual(rc_nested, 0)
            self.assertIn("Packaged 4 dataset files (2 tile classes)", nested_out.getvalue())
            with zipfile.ZipFile(nested_build / "data_set.zip", "r") as dzf:
                self.assertEqual(
                    set(dzf.namelist()),
                    {
                        "tile/1m/tile_001.png",
                        "tile/bad/bg_001.png",
                        "table/frame_raw.png",
                        "table/frame_boxes.txt",
                    },
                )

            # Table-only dataset dir (0 tile images) is packaged cleanly as well
            table_only_data = tmp / "table_only_data_set"
            (table_only_data / "table").mkdir(parents=True)
            (table_only_data / "table" / "board_raw.png").write_bytes(_build_minimal_png_bytes())
            (table_only_data / "table" / "board_boxes.txt").write_text("0,0,10,10\n", encoding="utf-8")
            table_only_build = tmp / "table_only_build"
            table_only_out = io.StringIO()
            with mock.patch.object(sys, "stdout", table_only_out):
                rc_table_only = start_training.main(
                    [
                        "--package-only",
                        "--config",
                        "vision_training/configs/gpu_100epochs.json",
                        "--stage",
                        "detector",
                        "--data-dir",
                        str(table_only_data),
                        "--build-dir",
                        str(table_only_build),
                    ]
                )
            self.assertEqual(rc_table_only, 0)
            self.assertIn("Packaged 2 dataset files (0 tile classes)", table_only_out.getvalue())
            with zipfile.ZipFile(table_only_build / "data_set.zip", "r") as dzf:
                self.assertEqual(
                    set(dzf.namelist()),
                    {"table/board_raw.png", "table/board_boxes.txt"},
                )

            # --package-only WITHOUT --config succeeds, emits all 3 files, leaves notebook TRAIN_CONFIG untouched,
            # and ignores training-only parameters (e.g. bad --wait-retries, conflicting runtime flags, gdrive without rclone.conf)
            no_cfg_build = tmp / "no_cfg_build"
            with mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.dict(
                os.environ, {"RCLONE_CONFIG": "", "APPDATA": ""}, clear=False
            ), mock.patch("vision_training.start_training.Path.home", return_value=tmp / "empty_home"):
                rc_no_cfg = start_training.main(
                    [
                        "--package-only",
                        "--target",
                        "local",
                        "--existing-runtime",
                        "runtimes/r-1",
                        "--runtime-name",
                        "runtimes/r-2",
                        "--run-remote-tests",
                        "--wait-retries",
                        "-5",
                        "--wait-interval",
                        "-1",
                        "--drive-mount-method",
                        "gdrive",
                        "--data-dir",
                        str(nested_data),
                        "--build-dir",
                        str(no_cfg_build),
                    ]
                )
            self.assertEqual(rc_no_cfg, 0)
            self.assertEqual(
                sorted(p.name for p in no_cfg_build.iterdir()),
                ["colab_train_cnn.ipynb", "data_set.zip", "mahjong_cnn_bundle.zip"],
            )
            no_cfg_nb = json.loads((no_cfg_build / "colab_train_cnn.ipynb").read_text(encoding="utf-8"))
            no_cfg_blob = "\n".join(
                "".join(c.get("source", []))
                for c in no_cfg_nb.get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn('TRAIN_CONFIG = "vision_training/configs/gpu_100epochs.json"', no_cfg_blob)
            self.assertIn('DRIVE_MOUNT_METHOD = "gdrive"', no_cfg_blob)
            with zipfile.ZipFile(no_cfg_build / "mahjong_cnn_bundle.zip", "r") as bzf:
                bnames = set(bzf.namelist())
                self.assertNotIn("vision_training/cnn/synthetic_board.py", bnames)
                self.assertIn("vision_training/train_cnn.py", bnames)

    def test_extract_dataset_zip_layouts_and_zip_slip(self) -> None:
        png = _build_minimal_png_bytes()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1) Supported flat & nested tile/ layouts + __MACOSX noise + directory entries
            mixed_zip = tmp / "mixed_data_set.zip"
            with zipfile.ZipFile(mixed_zip, "w") as zf:
                zf.writestr("1m/", b"")
                zf.writestr("1m/a.png", png)
                zf.writestr("data_set/2p/b.png", png)
                zf.writestr("vision_training/data_set/7z/c.png", png)
                zf.writestr("vision_training/data_set/bad/d.png", png)
                zf.writestr("tile/3s/e.png", png)
                zf.writestr("data_set/tile/4m/f.png", png)
                zf.writestr("vision_training/data_set/tile/9p/g.png", png)
                zf.writestr("table/frame_raw.png", png)
                zf.writestr("data_set/table/frame_boxes.txt", b"10x10\n")
                zf.writestr("__MACOSX/1m/._a.png", b"junk")

            dest = tmp / "extracted"
            extracted = start_training.extract_dataset_zip(mixed_zip, dest)
            self.assertEqual(len(extracted), 9)
            self.assertTrue((dest / "1m" / "a.png").is_file())
            self.assertTrue((dest / "2p" / "b.png").is_file())
            self.assertTrue((dest / "7z" / "c.png").is_file())
            self.assertTrue((dest / "bad" / "d.png").is_file())
            self.assertTrue((dest / "tile" / "3s" / "e.png").is_file())
            self.assertTrue((dest / "tile" / "4m" / "f.png").is_file())
            self.assertTrue((dest / "tile" / "9p" / "g.png").is_file())
            self.assertTrue((dest / "table" / "frame_raw.png").is_file())
            self.assertTrue((dest / "table" / "frame_boxes.txt").is_file())
            self.assertFalse((dest / "__MACOSX").exists())

            # 2) Zip-Slip traversal variants must all raise ValueError
            evil_members = (
                "../escape.png",
                "data_set/../../escape.png",
                "vision_training/data_set/../../../escape.png",
                "/etc/passwd",
                "C:\\evil.png",
                "..\\win_escape.png",
                "../evil_dir/",
            )
            for idx, evil_name in enumerate(evil_members):
                evil_zip = tmp / f"evil_{idx}.zip"
                with zipfile.ZipFile(evil_zip, "w") as zf:
                    zf.writestr(evil_name, b"evil")
                with self.assertRaises(ValueError, msg=f"Failed to reject {evil_name!r}"):
                    start_training.extract_dataset_zip(evil_zip, tmp / f"out_{idx}")

    def test_resolve_colab_access_token_precedence_and_refresh(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                direct_tok_file = tmp / "direct.json"
                direct_tok_file.write_text(
                    json.dumps(
                        {
                            "access_token": "file-direct-tok",
                            "expiry": (datetime.now(timezone.utc) + timedelta(hours=1))
                            .isoformat()
                            .replace("+00:00", "Z"),
                        }
                    ),
                    encoding="utf-8",
                )
                refresh_tok_file = tmp / "refresh.json"
                refresh_tok_file.write_text(
                    json.dumps(
                        {
                            "access_token": "expired-tok",
                            "expiry": "2020-01-01T00:00:00Z",
                            "refresh_token": "rtok-1",
                            "client_id": "cid",
                            "client_secret": "csec",
                            "token_uri": f"http://127.0.0.1:{srv.server_port}/oauth2/token",
                        }
                    ),
                    encoding="utf-8",
                )

                with mock.patch.dict(os.environ, {"COLAB_ACCESS_TOKEN": "env-tok"}, clear=False):
                    self.assertEqual(
                        start_training.resolve_colab_access_token(
                            access_token="cli-tok", token_file=direct_tok_file
                        ),
                        "cli-tok",
                    )
                    self.assertEqual(
                        start_training.resolve_colab_access_token(token_file=direct_tok_file),
                        "env-tok",
                    )

                with mock.patch.dict(
                    os.environ,
                    {"COLAB_ACCESS_TOKEN": "", "GOOGLE_OAUTH_ACCESS_TOKEN": ""},
                    clear=False,
                ):
                    self.assertEqual(
                        start_training.resolve_colab_access_token(token_file=direct_tok_file),
                        "file-direct-tok",
                    )
                    self.assertEqual(
                        start_training.resolve_colab_access_token(token_file=refresh_tok_file),
                        "refreshed-oauth-tok",
                    )

                # Missing everywhere raises actionable ColabApiError
                empty_home = tmp / "empty_home"
                empty_home.mkdir()
                with mock.patch.dict(
                    os.environ,
                    {
                        "COLAB_ACCESS_TOKEN": "",
                        "GOOGLE_OAUTH_ACCESS_TOKEN": "",
                        "GOOGLE_APPLICATION_CREDENTIALS": "",
                        "APPDATA": "",
                        "COLAB_MCP_CONFIG": "",
                    },
                    clear=False,
                ), mock.patch("vision_training.start_training.shutil.which", return_value=None), mock.patch(
                    "vision_training.start_training.Path.home", return_value=empty_home
                ):
                    with self.assertRaises(start_training.ColabApiError) as ctx:
                        start_training.resolve_colab_access_token()
                    self.assertIn("colaboratory.googleapis.com", str(ctx.exception))
                    self.assertIn(start_training.COLAB_OAUTH_SCOPE, str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_rest_client_specs_and_lifecycle(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            client = start_training.ColabRestClient(
                access_token="oauth-abc",
                base_url=f"http://127.0.0.1:{srv.server_port}",
                quota_project="my-gcp-proj",
            )
            sub = client.get_subscription()
            self.assertEqual(sub["subscriptionTier"], "SUBSCRIPTION_TIER_PRO")

            self.assertEqual(
                client.select_runtime_spec(accelerator="T4", high_mem=False),
                {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="T4", high_mem=True),
                {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="AUTO"),
                {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="NONE"),
                {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
            )
            with self.assertRaises(start_training.ColabApiError) as ctx:
                client.select_runtime_spec(accelerator="A100")
            self.assertIn("eligible=False", str(ctx.exception))

            rt = client.create_runtime(
                {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
            )
            self.assertEqual(rt["name"], "runtimes/rt-created")
            self.assertIn("connectionInfo", rt)
            self.assertEqual(state.op_polls, 2)

            # Fallback from :wait 405 -> GET operation -> get_runtime
            rt_nowait = client.wait_operation("operations/op-nowait", poll_interval=0.05)
            self.assertEqual(rt_nowait["name"], "runtimes/rt-nowait")

            client.delete_runtime("rt-created")
            self.assertIn("runtimes/rt-created", state.deleted_runtimes)

            # Verify headers on REST calls
            _, _, first_hdrs = state.calls[0]
            self.assertEqual(first_hdrs.get("authorization"), "Bearer oauth-abc")
            self.assertEqual(first_hdrs.get("x-colab-client-agent"), start_training.COLAB_CLIENT_AGENT)
            self.assertEqual(first_hdrs.get("x-goog-user-project"), "my-gcp-proj")
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_jupyter_chunked_upload_download_fallback_and_zip_slip(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-2")
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            rest = start_training.ColabRestClient(
                access_token="oauth-abc",
                base_url=f"http://127.0.0.1:{srv.server_port}",
            )
            # Trigger token refresh on near-expiry expireTime
            runtime = {
                "name": "runtimes/rt-1",
                "connectionInfo": {
                    "url": f"http://127.0.0.1:{srv.server_port}",
                    "token": "stale-tok",
                    "expireTime": (datetime.now(timezone.utc) + timedelta(seconds=60))
                    .isoformat()
                    .replace("+00:00", "Z"),
                },
            }
            state.proxy_token = "proxy-tok-2"
            jupyter = start_training.ColabJupyterClient(rest_client=rest, runtime=runtime)

            self.assertEqual(jupyter.detect_content_prefix(), "content")
            self.assertEqual(jupyter.proxy_token, "proxy-tok-2")

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                src = tmp / "payload.bin"
                payload_bytes = b"0123456789ABCDEF" * 300  # 4800 bytes
                src.write_bytes(payload_bytes)

                jupyter.upload_file(src, "content/payload.bin", chunk_bytes=1500)
                chunks = state.upload_chunks["content/payload.bin"]
                self.assertEqual([c for c, _ in chunks], [1, 2, 3, -1])
                self.assertEqual(state.assembled_files["content/payload.bin"], payload_bytes)

                # Direct /files download
                dl1 = tmp / "dl1.bin"
                jupyter.download_file("content/payload.bin", dl1)
                self.assertEqual(dl1.read_bytes(), payload_bytes)

                # Fallback /api/contents base64 download
                state.use_files_endpoint = False
                dl2 = tmp / "dl2.bin"
                jupyter.download_file("content/payload.bin", dl2)
                self.assertEqual(dl2.read_bytes(), payload_bytes)

                # Zip extraction prefix stripping + Zip Slip rejection
                good_zip = tmp / "good_out.zip"
                with zipfile.ZipFile(good_zip, "w") as zf:
                    zf.writestr("vision_training/outputs/tile_cnn.onnx", b"ONNX1")
                    zf.writestr("outputs/nested/labels.json", b"{}")
                out_dir = tmp / "extracted"
                extracted = start_training.extract_outputs_zip(good_zip, out_dir)
                self.assertEqual(len(extracted), 2)
                self.assertEqual((out_dir / "tile_cnn.onnx").read_bytes(), b"ONNX1")
                self.assertEqual((out_dir / "nested" / "labels.json").read_bytes(), b"{}")

                bad_zip = tmp / "evil.zip"
                with zipfile.ZipFile(bad_zip, "w") as zf:
                    zf.writestr("../escape.txt", b"evil")
                with self.assertRaises(ValueError):
                    start_training.extract_outputs_zip(bad_zip, out_dir)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_websocket_execute_code_and_run_colab_rest_cleanup(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="Epoch 1 done\n")
        state = _MockColabState(ws.port)
        ws.event_log = state.event_log
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                bundle = tmp / "mahjong_cnn_bundle.zip"
                with zipfile.ZipFile(bundle, "w") as zf:
                    zf.writestr("vision_training/train_cnn.py", "print('ok')\n")
                build_dir = tmp / "build"
                build_dir.mkdir()
                out_dir = tmp / "outputs"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    stdout_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", stdout_buf):
                        rc = start_training.run_colab_rest_training(
                            bundle_path=bundle,
                            build_dir=build_dir,
                            output_dir=out_dir,
                            config_path="vision_training/configs/gpu_100epochs.json",
                            stage="tile",
                            access_token="tok-ok",
                            api_base_url=f"http://127.0.0.1:{srv.server_port}",
                            keep_runtime=False,
                            timeout=10.0,
                        )
                    self.assertEqual(rc, 0)
                    self.assertIn("Epoch 1 done", stdout_buf.getvalue())
                    self.assertEqual(ws.pong_payloads, [b"hb", b"hb"])
                    self.assertEqual(len(ws.received_codes), 2)
                    self.assertIn("_cleanup_content_root", ws.received_codes[0])
                    self.assertIn("train_cnn.py", ws.received_codes[1])
                    # Strict clean-before-upload order: create_session -> pre-upload cleanup -> upload -> training
                    self.assertEqual(
                        state.event_log,
                        [
                            ("SESSION", "create"),
                            ("EXEC", "cleanup"),
                            ("UPLOAD", "content/mahjong_cnn_bundle.zip"),
                            ("EXEC", "train"),
                        ],
                    )
                    self.assertEqual(ws.received_headers.get("x-colab-runtime-proxy-token"), "proxy-tok-1")
                    self.assertEqual((out_dir / "tile_cnn.onnx").read_bytes(), b"FAKE_ONNX_MODEL")
                    self.assertIn("runtimes/rt-created", state.deleted_runtimes)
                    self.assertIn("sess-1", state.deleted_sessions)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_run_colab_rest_training_deletes_runtime_on_failure_and_respects_keep_flags(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=True)
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                bundle = tmp / "mahjong_cnn_bundle.zip"
                with zipfile.ZipFile(bundle, "w") as zf:
                    zf.writestr("vision_training/train_cnn.py", "print('ok')\n")
                build_dir = tmp / "build"
                build_dir.mkdir()
                out_dir = tmp / "outputs"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    with self.assertRaises(start_training.ColabApiError):
                        start_training.run_colab_rest_training(
                            bundle_path=bundle,
                            build_dir=build_dir,
                            output_dir=out_dir,
                            config_path="vision_training/configs/gpu_100epochs.json",
                            stage="all",
                            access_token="tok-ok",
                            api_base_url=f"http://127.0.0.1:{srv.server_port}",
                            keep_runtime=False,
                            timeout=10.0,
                        )
                    self.assertEqual(state.deleted_runtimes, ["runtimes/rt-created"])

                    # When keep_runtime=True, runtime must NOT be deleted
                    state.deleted_runtimes.clear()
                    state.op_polls = 0
                    ws.fail_execution = False
                    rc = start_training.run_colab_rest_training(
                        bundle_path=bundle,
                        build_dir=build_dir,
                        output_dir=out_dir,
                        config_path="vision_training/configs/gpu_100epochs.json",
                        stage="all",
                        access_token="tok-ok",
                        api_base_url=f"http://127.0.0.1:{srv.server_port}",
                        keep_runtime=True,
                        timeout=10.0,
                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual(state.deleted_runtimes, [])

                    # Reusing --runtime-name must NOT delete the pre-existing runtime
                    state.deleted_runtimes.clear()
                    rc_reuse = start_training.run_colab_rest_training(
                        bundle_path=bundle,
                        build_dir=build_dir,
                        output_dir=out_dir,
                        config_path="vision_training/configs/gpu_100epochs.json",
                        stage="all",
                        access_token="tok-ok",
                        api_base_url=f"http://127.0.0.1:{srv.server_port}",
                        runtime_name="runtimes/rt-existing",
                        keep_runtime=False,
                    )
                    self.assertEqual(rc_reuse, 0)
                    self.assertEqual(state.deleted_runtimes, [])

                    # --list-specs exits 0 without creating bundle
                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc_list = start_training.main(
                            [
                                "--list-specs",
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                                "--build-dir",
                                str(tmp / "unused_build"),
                            ]
                        )
                    self.assertEqual(rc_list, 0)
                    self.assertIn("VARIANT_GPU", out_buf.getvalue())
                    self.assertFalse((tmp / "unused_build").exists())
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_resolve_colab_quota_project_and_mcp_credentials(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                fake_home = tmp / "home"
                adc_path = fake_home / ".config" / "gcloud" / "application_default_credentials.json"
                adc_path.parent.mkdir(parents=True)
                adc_path.write_text(
                    json.dumps(
                        {
                            "client_id": "cid",
                            "client_secret": "csec",
                            "refresh_token": "rtok",
                            "quota_project_id": "adc-quota-proj",
                        }
                    ),
                    encoding="utf-8",
                )
                mcp_path = fake_home / ".gemini" / "config" / "mcp_config.json"
                mcp_path.parent.mkdir(parents=True)
                mcp_path.write_text(
                    json.dumps(
                        {
                            "mcpServers": {
                                "colab": {
                                    "serverUrl": "https://colaboratory.googleapis.com/mcp",
                                    "headers": {
                                        "x-goog-user-project": "mcp-quota-proj",
                                        "Authorization": "Bearer mcp-bearer-tok",
                                    },
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                tok_file = tmp / "tok.json"
                tok_file.write_text(
                    json.dumps({"access_token": "tok-1", "quota_project_id": "tokfile-proj"}),
                    encoding="utf-8",
                )

                clean_env = {
                    "COLAB_QUOTA_PROJECT": "",
                    "GOOGLE_CLOUD_QUOTA_PROJECT": "",
                    "GOOGLE_CLOUD_PROJECT": "",
                    "GOOGLE_APPLICATION_CREDENTIALS": "",
                    "APPDATA": "",
                    "COLAB_MCP_CONFIG": "",
                    "COLAB_ACCESS_TOKEN": "",
                    "GOOGLE_OAUTH_ACCESS_TOKEN": "",
                }
                with mock.patch.dict(os.environ, clean_env, clear=False), mock.patch(
                    "vision_training.start_training.Path.home", return_value=fake_home
                ), mock.patch("vision_training.start_training.shutil.which", return_value=None):
                    self.assertEqual(
                        start_training.resolve_colab_quota_project(
                            quota_project="cli-proj", token_file=tok_file
                        ),
                        "cli-proj",
                    )
                    with mock.patch.dict(os.environ, {"COLAB_QUOTA_PROJECT": "env-proj"}, clear=False):
                        self.assertEqual(
                            start_training.resolve_colab_quota_project(token_file=tok_file),
                            "env-proj",
                        )
                    self.assertEqual(
                        start_training.resolve_colab_quota_project(token_file=tok_file),
                        "tokfile-proj",
                    )
                    self.assertEqual(start_training.resolve_colab_quota_project(), "adc-quota-proj")

                    # Without ADC file, falls back to Colab MCP config x-goog-user-project & Bearer
                    adc_path.unlink()
                    self.assertEqual(start_training.resolve_colab_quota_project(), "mcp-quota-proj")
                    self.assertEqual(start_training.resolve_colab_access_token(), "mcp-bearer-tok")

                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc = start_training.main(
                            [
                                "--list-specs",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc, 0)
                    _, _, sent_hdrs = state.calls[-1]
                    self.assertEqual(sent_hdrs.get("authorization"), "Bearer mcp-bearer-tok")
                    self.assertEqual(sent_hdrs.get("x-goog-user-project"), "mcp-quota-proj")
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_empty_dataset_rejected_before_remote_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            empty_data = tmp / "empty_data"
            empty_data.mkdir()
            (empty_data / ".gitkeep").write_text("", encoding="utf-8")
            build_dir = tmp / "build"

            err_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", err_buf), mock.patch(
                "vision_training.start_training.run_colab_rest_training"
            ) as mock_colab:
                rc = start_training.main(
                    [
                        "--config",
                        "vision_training/configs/gpu_100epochs.json",
                        "--data-dir",
                        str(empty_data),
                        "--build-dir",
                        str(build_dir),
                    ]
                )
            self.assertEqual(rc, 1)
            self.assertIn("No dataset files found", err_buf.getvalue())
            mock_colab.assert_not_called()
            self.assertFalse((build_dir / "mahjong_cnn_bundle.zip").exists())

    def test_download_file_refreshes_on_404_expired_proxy_token(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-2")
        state = _MockColabState(ws.port, initial_token="proxy-tok-1")
        state.assembled_files["content/mahjong_cnn_outputs.zip"] = b"FRESH_OUT_ZIP"

        class _Expired404Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                if parsed.path == "/v1beta/runtimes/rt-404":
                    body = json.dumps(
                        {
                            "name": "runtimes/rt-404",
                            "connectionInfo": {
                                "url": f"http://127.0.0.1:{self.server.server_port}",
                                "token": "proxy-tok-2",
                                "expireTime": (
                                    datetime.now(timezone.utc) + timedelta(hours=1)
                                ).isoformat().replace("+00:00", "Z"),
                            },
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if hdrs.get("x-colab-runtime-proxy-token") != "proxy-tok-2":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                raw = state.assembled_files["content/mahjong_cnn_outputs.zip"]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Expired404Handler)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            rest = start_training.ColabRestClient(
                access_token="oauth-abc",
                base_url=f"http://127.0.0.1:{srv.server_port}",
            )
            runtime = {
                "name": "runtimes/rt-404",
                "connectionInfo": {
                    "url": f"http://127.0.0.1:{srv.server_port}",
                    "token": "proxy-tok-1",
                    "expireTime": (datetime.now(timezone.utc) + timedelta(hours=1))
                    .isoformat()
                    .replace("+00:00", "Z"),
                },
            }
            jupyter = start_training.ColabJupyterClient(rest_client=rest, runtime=runtime)
            with tempfile.TemporaryDirectory() as tmpdir:
                out = Path(tmpdir) / "out.zip"
                jupyter.download_file("content/mahjong_cnn_outputs.zip", out)
                self.assertEqual(out.read_bytes(), b"FRESH_OUT_ZIP")
                self.assertEqual(jupyter.proxy_token, "proxy-tok-2")
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_websocket_drop_triggers_poll_fallback(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        state.assembled_files["content/mahjong_cnn_work/train.log"] = b"Epoch 1/1\nDone\n"
        state.assembled_files["content/mahjong_cnn_work/train_status.json"] = json.dumps(
            {"done": True, "returncode": 0, "message": "ok"}
        ).encode("utf-8")
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                bundle = tmp / "mahjong_cnn_bundle.zip"
                with zipfile.ZipFile(bundle, "w") as zf:
                    zf.writestr("vision_training/train_cnn.py", "print('ok')\n")
                build_dir = tmp / "build"
                build_dir.mkdir()
                out_dir = tmp / "outputs"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "execute_code",
                    side_effect=[None, start_training._WebSocketDisconnectedError("dropped")],
                ):
                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc = start_training.run_colab_rest_training(
                            bundle_path=bundle,
                            build_dir=build_dir,
                            output_dir=out_dir,
                            config_path="vision_training/configs/gpu_100epochs.json",
                            stage="tile",
                            access_token="tok-ok",
                            api_base_url=f"http://127.0.0.1:{srv.server_port}",
                            timeout=10.0,
                        )
                self.assertEqual(rc, 0)
                self.assertIn("Epoch 1/1", out_buf.getvalue())
                self.assertEqual((out_dir / "tile_cnn.onnx").read_bytes(), b"FAKE_ONNX_MODEL")
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_drive_mount_method_normalization_and_notebook_patching(self) -> None:
        self.assertEqual(start_training.DEFAULT_DRIVE_DATA_DIR, "MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip")
        self.assertEqual(
            start_training.DEFAULT_DRIVE_PROJECT_DIR,
            "/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play",
        )
        default_cli = start_training.parse_args([])
        self.assertIsNone(default_cli.drive_mount_method)
        self.assertEqual(default_cli.drive_data_dir, "MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip")
        self.assertEqual(default_cli.drive_project_dir, "/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play")
        self.assertEqual(start_training.parse_args(["--drive-mount-method", "gdrive"]).drive_mount_method, "gdrive")
        with mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                start_training.parse_args(["--drive-mount-method", "rclone"])

        self.assertEqual(start_training.normalize_drive_mount_method("none"), "none")
        self.assertEqual(start_training.normalize_drive_mount_method("drive_mount"), "drive_mount")
        self.assertEqual(start_training.normalize_drive_mount_method("drive.mount"), "drive_mount")
        self.assertEqual(start_training.normalize_drive_mount_method("drive.mount()"), "drive_mount")
        self.assertEqual(start_training.normalize_drive_mount_method("gdrive"), "gdrive")
        with self.assertRaises(ValueError):
            start_training.normalize_drive_mount_method("rclone")
        with self.assertRaises(ValueError):
            start_training.normalize_drive_mount_method("invalid-method")

        self.assertEqual(start_training.normalize_rclone_remote("gdrive:"), "gdrive")
        with self.assertRaises(ValueError):
            start_training.normalize_rclone_remote("bad/remote")

        template = VISION_DIR / "colab_train_cnn.ipynb"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            default_nb = tmp / "default.ipynb"
            start_training.patch_colab_notebook(
                template,
                default_nb,
                config_path=None,
                stage="tile",
            )
            default_parsed = json.loads(default_nb.read_text(encoding="utf-8"))
            default_blob = "\n".join(
                "".join(c.get("source", []))
                for c in default_parsed.get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn('TRAIN_CONFIG = "vision_training/configs/gpu_100epochs.json"', default_blob)
            self.assertIn('DRIVE_MOUNT_METHOD = "drive_mount"', default_blob)
            self.assertIn('DRIVE_DATA_DIR = "MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip"', default_blob)
            self.assertIn('DRIVE_PROJECT_DIR = "/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play"', default_blob)
            self.assertNotIn("synthetic_board", default_blob)
            self.assertIn("scan_tile_dataset", default_blob)
            self.assertIn("scan_table_dataset", default_blob)

            gdrive_nb = tmp / "gdrive.ipynb"
            start_training.patch_colab_notebook(
                template,
                gdrive_nb,
                config_path="vision_training/configs/tpu_100epochs.json",
                stage="all",
                drive_mount_method="gdrive",
                rclone_remote="my_gd:",
                drive_data_dir="MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip",
                drive_project_dir="/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play",
            )
            gdrive_parsed = json.loads(gdrive_nb.read_text(encoding="utf-8"))
            gdrive_blob = "\n".join(
                "".join(c.get("source", []))
                for c in gdrive_parsed.get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn('DRIVE_MOUNT_METHOD = "gdrive"', gdrive_blob)
            self.assertIn('RCLONE_REMOTE = "my_gd"', gdrive_blob)
            self.assertIn('DRIVE_DATA_DIR = "MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"', gdrive_blob)
            self.assertIn('DRIVE_PROJECT_DIR = "/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play"', gdrive_blob)
            for idx, cell in enumerate(gdrive_parsed.get("cells", [])):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    ast.parse(src, filename=f"patched_cell_{idx}")

    def test_rclone_config_resolution_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_home = tmp / "home"
            xdg_cfg = fake_home / ".config" / "rclone" / "rclone.conf"
            xdg_cfg.parent.mkdir(parents=True)
            xdg_cfg.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")

            env_cfg = tmp / "env_rclone.conf"
            env_cfg.write_text("[other]\ntype = s3\n", encoding="utf-8")

            explicit_cfg = tmp / "explicit_rclone.conf"
            explicit_cfg.write_text("[my_drive]\ntype = drive\ntoken = {}\n", encoding="utf-8")

            clean_env = {"RCLONE_CONFIG": "", "APPDATA": ""}
            with mock.patch.dict(os.environ, clean_env, clear=False), mock.patch(
                "vision_training.start_training.Path.home", return_value=fake_home
            ):
                self.assertEqual(start_training.resolve_rclone_config_path(explicit_cfg), explicit_cfg)
                with mock.patch.dict(os.environ, {"RCLONE_CONFIG": str(env_cfg)}, clear=False):
                    self.assertEqual(start_training.resolve_rclone_config_path(), env_cfg)
                self.assertEqual(start_training.resolve_rclone_config_path(), xdg_cfg)

                start_training.validate_rclone_config(explicit_cfg, "my_drive")
                with self.assertRaises(start_training.ColabApiError) as ctx:
                    start_training.validate_rclone_config(explicit_cfg, "gdrive")
                self.assertIn("my_drive", str(ctx.exception))

                xdg_cfg.unlink()
                with self.assertRaises(start_training.ColabApiError) as missing_ctx:
                    start_training.resolve_rclone_config_path()
                self.assertIn("rclone config", str(missing_ctx.exception))

    def test_build_remote_training_script_drive_mount_modes_ast(self) -> None:
        for method in ("none", "drive_mount", "gdrive"):
            script = start_training.build_remote_training_script(
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="tile",
                run_remote_tests=True,
                drive_mount_method=method,
                rclone_remote="gdrive:",
                drive_data_dir="MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip",
            )
            ast.parse(script, filename=f"remote_{method}.py")
            self.assertIn(f"DRIVE_MOUNT_METHOD = {method!r}", script)
            self.assertIn("RUN_REMOTE_TESTS = True", script)
        with self.assertRaises(ValueError):
            start_training.build_remote_training_script(
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="tile",
                drive_mount_method="rclone",
            )
        cleanup_script = start_training.build_remote_cleanup_script()
        ast.parse(cleanup_script, filename="remote_cleanup.py")
        self.assertIn("_cleanup_content_root", cleanup_script)
        self.assertIn("os.path.ismount", cleanup_script)
        self.assertIn('entry.name == "drive"', cleanup_script)
        self.assertIn('".git"', cleanup_script)
        self.assertNotIn("DRIVE_MOUNT_METHOD", cleanup_script)

        default_script = start_training.build_remote_training_script(
            config_path="vision_training/configs/tpu_100epochs.json",
            stage="tile",
            drive_mount_method="gdrive",
            rclone_remote="gdrive",
        )
        ast.parse(default_script, filename="remote_default.py")
        self.assertIn("RUN_REMOTE_TESTS = False", default_script)
        self.assertIn("TRAIN_CONFIG = 'vision_training/configs/tpu_100epochs.json'", default_script)
        self.assertIn("DRIVE_DATA_DIR = 'MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip'", default_script)
        self.assertIn("DRIVE_PROJECT_DIR = '/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play'", default_script)
        self.assertIn("--config", default_script)
        self.assertIn("rclone", default_script)
        self.assertIn("copyto", default_script)
        self.assertIn("/content/data_set.zip", default_script)
        self.assertIn("_extract_dataset_zip", default_script)
        self.assertIn("_safe_extract_bundle_zip", default_script)
        self.assertNotIn("_cleanup_content_root", default_script)
        self.assertIn("_resolve_drive_dataset_zip", default_script)
        self.assertNotIn("_build_drive_dataset_zip_candidates", default_script)
        self.assertNotIn("_build_drive_dataset_dir_candidates", default_script)
        self.assertNotIn("zf.extractall(", default_script)
        self.assertIn("drive.mount", default_script)
        with self.assertRaises(ValueError):
            start_training.build_remote_training_script(config_path=None, stage="all", run_remote_tests=False)

    def test_upload_behavior_none_vs_gdrive_and_drive_mount(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="OK\n")
        state = _MockColabState(ws.port)
        ws.event_log = state.event_log
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "tile" / "1m").mkdir(parents=True)
                (data_dir / "tile" / "9s").mkdir(parents=True)
                (data_dir / "table").mkdir(parents=True)
                (data_dir / ".gitkeep").write_text("", encoding="utf-8")
                (data_dir / "tile" / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                (data_dir / "tile" / "9s" / "b.png").write_bytes(_build_minimal_png_bytes())
                (data_dir / "table" / "board_raw.png").write_bytes(_build_minimal_png_bytes())
                (data_dir / "table" / "board_boxes.txt").write_text("0,0,10,10\n", encoding="utf-8")
                rclone_cfg = tmp / "rclone.conf"
                rclone_bytes = b"[gdrive]\ntype = drive\nscope = drive\n"
                rclone_cfg.write_bytes(rclone_bytes)

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    # 1) --drive-mount-method none (and omitted default): packages & uploads BOTH bundle + data_set.zip
                    state.event_log.clear()
                    rc_none = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "tile",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(tmp / "build_none"),
                            "--output-dir",
                            str(tmp / "out_none"),
                            "--drive-mount-method",
                            "none",
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                    self.assertEqual(rc_none, 0)
                    self.assertEqual(
                        state.event_log,
                        [
                            ("SESSION", "create"),
                            ("EXEC", "cleanup"),
                            ("UPLOAD", "content/mahjong_cnn_bundle.zip"),
                            ("UPLOAD", "content/data_set.zip"),
                            ("EXEC", "train"),
                        ],
                    )
                    self.assertIn("content/mahjong_cnn_bundle.zip", state.assembled_files)
                    self.assertIn("content/data_set.zip", state.assembled_files)
                    self.assertNotIn("content/rclone.conf", state.assembled_files)
                    self.assertTrue((tmp / "build_none" / "data_set.zip").is_file())

                    with zipfile.ZipFile(io.BytesIO(state.assembled_files["content/mahjong_cnn_bundle.zip"])) as bzf:
                        self.assertFalse(any(n.startswith("vision_training/data_set/") for n in bzf.namelist()))
                    with zipfile.ZipFile(io.BytesIO(state.assembled_files["content/data_set.zip"])) as dzf:
                        self.assertEqual(
                            set(dzf.namelist()),
                            {
                                "tile/1m/a.png",
                                "tile/9s/b.png",
                                "table/board_raw.png",
                                "table/board_boxes.txt",
                            },
                        )

                    # 2) --drive-mount-method gdrive with NON-EMPTY local data_dir:
                    #    MUST NOT walk data_dir or package data_set.zip; runs pre-upload cleanup, then uploads ONLY bundle + rclone.conf!
                    state.assembled_files = {
                        "content/mahjong_cnn_outputs.zip": state.assembled_files["content/mahjong_cnn_outputs.zip"]
                    }
                    state.upload_chunks.clear()
                    state.event_log.clear()
                    state.op_polls = 0
                    with mock.patch(
                        "vision_training.start_training.collect_dataset_files",
                        side_effect=AssertionError("collect_dataset_files must not be called in gdrive mode"),
                    ), mock.patch(
                        "vision_training.start_training.build_dataset_zip",
                        side_effect=AssertionError("build_dataset_zip must not be called in gdrive mode"),
                    ):
                        rc_gdrive = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_gdrive"),
                                "--output-dir",
                                str(tmp / "out_gdrive"),
                                "--drive-mount-method",
                                "gdrive",
                                "--rclone-remote",
                                "gdrive",
                                "--rclone-config",
                                str(rclone_cfg),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_gdrive, 0)
                    self.assertEqual(
                        state.event_log,
                        [
                            ("SESSION", "create"),
                            ("EXEC", "cleanup"),
                            ("UPLOAD", "content/mahjong_cnn_bundle.zip"),
                            ("UPLOAD", "content/rclone.conf"),
                            ("EXEC", "train"),
                        ],
                    )
                    self.assertIn("content/mahjong_cnn_bundle.zip", state.assembled_files)
                    self.assertEqual(state.assembled_files.get("content/rclone.conf"), rclone_bytes)
                    self.assertNotIn("content/data_set.zip", state.assembled_files)
                    self.assertNotIn("content/data_set.zip", state.upload_chunks)
                    self.assertEqual(
                        sorted(p.name for p in (tmp / "build_gdrive").iterdir()),
                        ["colab_train_cnn.ipynb", "mahjong_cnn_bundle.zip", "mahjong_cnn_outputs.zip"],
                    )

                    # 3) --drive-mount-method drive_mount with NON-EMPTY local data_dir:
                    #    MUST NOT walk data_dir or package data_set.zip; runs pre-upload cleanup, then uploads ONLY mahjong_cnn_bundle.zip!
                    state.assembled_files = {
                        "content/mahjong_cnn_outputs.zip": state.assembled_files["content/mahjong_cnn_outputs.zip"]
                    }
                    state.upload_chunks.clear()
                    state.event_log.clear()
                    state.op_polls = 0
                    with mock.patch.object(sys, "stderr", io.StringIO()), mock.patch(
                        "vision_training.start_training.collect_dataset_files",
                        side_effect=AssertionError("collect_dataset_files must not be called in drive_mount mode"),
                    ), mock.patch(
                        "vision_training.start_training.build_dataset_zip",
                        side_effect=AssertionError("build_dataset_zip must not be called in drive_mount mode"),
                    ):
                        rc_dm = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_dm"),
                                "--output-dir",
                                str(tmp / "out_dm"),
                                "--drive-mount-method",
                                "drive_mount",
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_dm, 0)
                    self.assertEqual(
                        state.event_log,
                        [
                            ("SESSION", "create"),
                            ("EXEC", "cleanup"),
                            ("UPLOAD", "content/mahjong_cnn_bundle.zip"),
                            ("EXEC", "train"),
                        ],
                    )
                    self.assertIn("content/mahjong_cnn_bundle.zip", state.assembled_files)
                    self.assertNotIn("content/data_set.zip", state.assembled_files)
                    self.assertNotIn("content/rclone.conf", state.assembled_files)
                    self.assertEqual(
                        sorted(p.name for p in (tmp / "build_dm").iterdir()),
                        ["colab_train_cnn.ipynb", "mahjong_cnn_bundle.zip", "mahjong_cnn_outputs.zip"],
                    )
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_remote_script_dataset_resolution_strict_lookup_and_startup_cleanup(self) -> None:
        png = _build_minimal_png_bytes()

        def _load_remote_helpers(
            *,
            drive_mount_method: str,
            drive_data_dir: str,
            drive_project_dir: str,
            root_dir: Path,
            mydrive_root: Path,
        ) -> dict:
            script = start_training.build_remote_training_script(
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="tile",
                drive_mount_method=drive_mount_method,
                rclone_remote="gdrive",
                drive_data_dir=drive_data_dir,
                drive_project_dir=drive_project_dir,
            )
            prefix = script.split("\ntry:\n", 1)[0]
            ns: dict = {}
            exec(compile(prefix, "remote_helpers.py", "exec"), ns)
            ns["ROOT_DIR"] = root_dir
            ns["WORK_DIR"] = root_dir / "mahjong_cnn_work"
            ns["OUTPUT_ZIP"] = root_dir / "mahjong_cnn_outputs.zip"
            ns["STAGED_DATASET_ZIP"] = root_dir / "data_set.zip"
            ns["LOCAL_DATASET_ZIP_CANDIDATES"] = [root_dir / "data_set.zip"]
            ns["MYDRIVE_ROOT"] = mydrive_root
            ns["DRIVE_MOUNT_ROOT"] = mydrive_root.parent
            return ns

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 0) _resolve_drive_path handles all 3 formats without double MyDrive
            ns0 = _load_remote_helpers(
                drive_mount_method="gdrive",
                drive_data_dir="MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip",
                drive_project_dir="/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play",
                root_dir=tmp / "case0" / "content",
                mydrive_root=Path("/content/drive/MyDrive"),
            )
            self.assertEqual(
                ns0["_resolve_drive_path"]("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
                Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            )
            self.assertEqual(
                ns0["_resolve_drive_path"]("MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip"),
                Path("/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            )
            self.assertEqual(
                ns0["_resolve_drive_path"]("MyDrive"),
                Path("/content/drive/MyDrive"),
            )
            self.assertEqual(
                ns0["_resolve_drive_path"]("AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
                Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            )
            self.assertEqual(
                ns0["_resolve_drive_dataset_zip"](Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play")),
                Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            )
            self.assertEqual(
                ns0["_resolve_drive_dataset_zip"](Path("/content/drive/MyDrive/AI/custom.zip")),
                Path("/content/drive/MyDrive/AI/custom.zip"),
            )

            # Case 1: gdrive mode resolves MyDrive/... without double MyDrive, ignores pre-populated WORK_DIR
            # and stale /content/data_set.zip, and pulls strictly via `rclone copyto`
            root1 = tmp / "case1" / "content"
            mydrive1 = tmp / "case1" / "drive" / "MyDrive"
            proj1 = mydrive1 / "AI" / "mahjongsoul-WhatShould-I-Play"
            proj1.mkdir(parents=True)
            root1.mkdir(parents=True)

            # Plant stale local data_set.zip AND stale WORK_DIR/vision_training/data_set (must NOT shadow Drive!)
            with zipfile.ZipFile(root1 / "data_set.zip", "w") as zf:
                zf.writestr("tile/9m/stale_local.png", png)
            stale_work_ds = root1 / "mahjong_cnn_work" / "vision_training" / "data_set" / "tile" / "8m"
            stale_work_ds.mkdir(parents=True)
            (stale_work_ds / "stale_work.png").write_bytes(png)

            drive_zip1 = proj1 / "data_set.zip"
            with zipfile.ZipFile(drive_zip1, "w") as zf:
                zf.writestr("tile/1m/from_zip.png", png)
                zf.writestr("data_set/tile/2p/from_zip_2.png", png)
                zf.writestr("vision_training/data_set/tile/bad/from_zip_3.png", png)
                zf.writestr("table/frame_raw.png", png)
                zf.writestr("table/frame_boxes.txt", b"796x597\n")

            ns1 = _load_remote_helpers(
                drive_mount_method="gdrive",
                drive_data_dir="MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip",
                drive_project_dir="/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play",
                root_dir=root1,
                mydrive_root=mydrive1,
            )
            recorded_cmds: list[list[str]] = []

            def _fake_run_and_log(cmd, log_fh):
                recorded_cmds.append(list(cmd))
                if cmd[:2] == ["rclone", "copyto"]:
                    rel = cmd[2].split(":", 1)[1]
                    src_file = mydrive1 / rel
                    Path(cmd[3]).write_bytes(src_file.read_bytes())
                    return 0
                return 1

            ns1["_run_and_log"] = _fake_run_and_log
            logs1: list[str] = []
            cfg1 = tmp / "case1" / "rclone.conf"
            cfg1.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
            ns1["_prepare_dataset"](cfg1, logs1.append, io.StringIO())

            self.assertEqual(len(recorded_cmds), 1)
            self.assertEqual(
                recorded_cmds[0][:3],
                ["rclone", "copyto", "gdrive:AI/mahjongsoul-WhatShould-I-Play/data_set.zip"],
            )
            self.assertEqual(recorded_cmds[0][3], str(root1 / "data_set.zip"))
            self.assertIn("--config", recorded_cmds[0])

            work_ds1 = ns1["WORK_DIR"] / "vision_training" / "data_set"
            self.assertTrue((work_ds1 / "tile" / "1m" / "from_zip.png").is_file())
            self.assertTrue((work_ds1 / "tile" / "2p" / "from_zip_2.png").is_file())
            self.assertTrue((work_ds1 / "tile" / "bad" / "from_zip_3.png").is_file())
            self.assertTrue((work_ds1 / "table" / "frame_raw.png").is_file())
            self.assertTrue((work_ds1 / "table" / "frame_boxes.txt").is_file())
            self.assertFalse((work_ds1 / "tile" / "9m" / "stale_local.png").exists())
            self.assertTrue(any("3 dataset images across 3 classes" in line for line in logs1))

            # Case 2: Directory DRIVE_DATA_DIR checks ONLY <DRIVE_DATA_DIR>/data_set.zip;
            # rclone copyto failure falls back to direct copy/read of that exact zip
            root2 = tmp / "case2" / "content"
            mydrive2 = tmp / "case2" / "drive" / "MyDrive"
            dir2 = mydrive2 / "AI" / "proj"
            dir2.mkdir(parents=True)
            root2.mkdir(parents=True)
            exact_zip2 = dir2 / "data_set.zip"
            with zipfile.ZipFile(exact_zip2, "w") as zf:
                zf.writestr("tile/5z/haku.png", png)

            ns2 = _load_remote_helpers(
                drive_mount_method="gdrive",
                drive_data_dir="MyDrive/AI/proj",
                drive_project_dir=str(dir2),
                root_dir=root2,
                mydrive_root=mydrive2,
            )
            ns2["_run_and_log"] = lambda cmd, log_fh: 1  # force rclone copyto failure
            logs2: list[str] = []
            ns2["_prepare_dataset"](cfg1, logs2.append, io.StringIO())
            self.assertTrue((ns2["WORK_DIR"] / "vision_training" / "data_set" / "tile" / "5z" / "haku.png").is_file())
            self.assertTrue(any("1 dataset images across 1 classes" in line for line in logs2))

            # Case 3: Relative path without MyDrive/ prefix (AI/custom_tiles.zip) resolves under MYDRIVE_ROOT
            root3 = tmp / "case3" / "content"
            mydrive3 = tmp / "case3" / "drive" / "MyDrive"
            (mydrive3 / "AI").mkdir(parents=True)
            root3.mkdir(parents=True)
            explicit_zip = mydrive3 / "AI" / "custom_tiles.zip"
            with zipfile.ZipFile(explicit_zip, "w") as zf:
                zf.writestr("tile/7z/chun.png", png)

            ns3 = _load_remote_helpers(
                drive_mount_method="drive_mount",
                drive_data_dir="AI/custom_tiles.zip",
                drive_project_dir="/content/drive/MyDrive/AI",
                root_dir=root3,
                mydrive_root=mydrive3,
            )
            ns3["_prepare_dataset"](None, lambda _m: None, io.StringIO())
            self.assertTrue((ns3["WORK_DIR"] / "vision_training" / "data_set" / "tile" / "7z" / "chun.png").is_file())

            # Case 4: STRICT lookup — NO auto-probing, NO unpacked Drive dir fallback, NO Priority 1 WORK_DIR bypass!
            root4 = tmp / "case4" / "content"
            mydrive4 = tmp / "case4" / "drive" / "MyDrive"
            proj4 = mydrive4 / "AI" / "proj"
            data4 = mydrive4 / "AI" / "data_set"
            proj4.mkdir(parents=True)
            (data4 / "tile" / "3s").mkdir(parents=True)
            (data4 / "tile" / "3s" / "unpacked_tile.png").write_bytes(png)
            # Even if sibling data_set.zip AND proj/data_set.zip AND WORK_DIR/vision_training/data_set exist,
            # missing <DRIVE_DATA_DIR>/data_set.zip MUST raise FileNotFoundError!
            with zipfile.ZipFile(mydrive4 / "AI" / "data_set.zip", "w") as zf:
                zf.writestr("tile/1m/sibling.png", png)
            with zipfile.ZipFile(proj4 / "data_set.zip", "w") as zf:
                zf.writestr("tile/1m/proj.png", png)
            prepop4 = root4 / "mahjong_cnn_work" / "vision_training" / "data_set" / "tile" / "1m"
            prepop4.mkdir(parents=True)
            (prepop4 / "prepop.png").write_bytes(png)

            ns4 = _load_remote_helpers(
                drive_mount_method="gdrive",
                drive_data_dir="MyDrive/AI/data_set",
                drive_project_dir="MyDrive/AI/proj",
                root_dir=root4,
                mydrive_root=mydrive4,
            )
            with self.assertRaises(FileNotFoundError) as err4:
                ns4["_prepare_dataset"](cfg1, lambda _m: None, io.StringIO())
            self.assertIn(str(data4 / "data_set.zip"), str(err4.exception))

            # Empty zip (0 dataset files) at exact DRIVE_DATA_DIR also raises FileNotFoundError immediately
            empty_zip4 = mydrive4 / "AI" / "empty.zip"
            with zipfile.ZipFile(empty_zip4, "w") as zf:
                zf.writestr(".gitkeep", b"")
            ns4_empty = _load_remote_helpers(
                drive_mount_method="drive_mount",
                drive_data_dir="MyDrive/AI/empty.zip",
                drive_project_dir="MyDrive/AI/proj",
                root_dir=root4,
                mydrive_root=mydrive4,
            )
            with self.assertRaises(FileNotFoundError) as err4_empty:
                ns4_empty["_prepare_dataset"](None, lambda _m: None, io.StringIO())
            self.assertIn("0 dataset files", str(err4_empty.exception))

            # Case 5: drive_mount_method='none' uses local data_set.zip and ignores Priority 1 WORK_DIR when zip is absent
            root5 = tmp / "case5" / "content"
            prepop5 = root5 / "mahjong_cnn_work" / "vision_training" / "data_set" / "tile" / "1m"
            prepop5.mkdir(parents=True)
            (prepop5 / "prepop.png").write_bytes(png)
            ns5_missing = _load_remote_helpers(
                drive_mount_method="none",
                drive_data_dir=start_training.DEFAULT_DRIVE_DATA_DIR,
                drive_project_dir=start_training.DEFAULT_DRIVE_PROJECT_DIR,
                root_dir=root5,
                mydrive_root=tmp / "case5" / "drive" / "MyDrive",
            )
            with self.assertRaises(FileNotFoundError):
                ns5_missing["_prepare_dataset"](None, lambda _m: None, io.StringIO())

            with zipfile.ZipFile(root5 / "data_set.zip", "w") as zf:
                zf.writestr("table/only_board.png", png)
                zf.writestr("table/only_board_boxes.txt", b"796x597\n")
            logs5: list[str] = []
            ns5_missing["_prepare_dataset"](None, logs5.append, io.StringIO())
            work_ds5 = ns5_missing["WORK_DIR"] / "vision_training" / "data_set"
            self.assertTrue((work_ds5 / "table" / "only_board.png").is_file())
            self.assertTrue((work_ds5 / "table" / "only_board_boxes.txt").is_file())
            self.assertTrue(any("2 dataset files" in line for line in logs5))

            # Case 6: Pre-upload cleanup script (pure /content cleanup, zero per-mode whitelist)
            # Wipes EVERYTHING under /content (including stale bundle/data_set.zip/rclone.conf/work/outputs)
            # EXCEPT 'drive' and active mountpoints; includes .git safety guard.
            def _load_cleanup_helpers(root_dir: Path) -> dict:
                script = start_training.build_remote_cleanup_script()
                tree = ast.parse(script, filename="remote_cleanup.py")
                helper_nodes = [
                    node
                    for node in tree.body
                    if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
                ]
                helper_mod = ast.Module(body=helper_nodes, type_ignores=[])
                ns: dict = {
                    "ROOT_DIR": root_dir,
                    "WORK_DIR": root_dir / "mahjong_cnn_work",
                    "OUTPUT_ZIP": root_dir / "mahjong_cnn_outputs.zip",
                }
                exec(compile(helper_mod, "cleanup_helpers.py", "exec"), ns)
                return ns

            clean_root = tmp / "cleanup_pre_upload"
            (clean_root / "drive" / "MyDrive").mkdir(parents=True)
            (clean_root / "drive" / "MyDrive" / "keep.txt").write_text("drive", encoding="utf-8")
            (clean_root / "custom_mount").mkdir()
            (clean_root / "custom_mount" / "keep.txt").write_text("mnt", encoding="utf-8")
            (clean_root / "mahjong_cnn_bundle.zip").write_bytes(b"stale_bundle")
            (clean_root / "data_set.zip").write_bytes(b"stale_ds")
            (clean_root / "rclone.conf").write_bytes(b"[gdrive]\n")
            (clean_root / "mahjong_cnn_work").mkdir()
            (clean_root / "mahjong_cnn_work" / "old.log").write_text("old", encoding="utf-8")
            (clean_root / "mahjong_cnn_outputs.zip").write_bytes(b"old_out")
            (clean_root / "sample_data").mkdir()
            (clean_root / "sample_data" / "mnist.csv").write_text("1,2\n", encoding="utf-8")
            (clean_root / "stale.txt").write_text("stale", encoding="utf-8")

            ns_clean = _load_cleanup_helpers(clean_root)
            real_ismount = os.path.ismount
            custom_mount_str = str(clean_root / "custom_mount")
            with mock.patch(
                "os.path.ismount",
                side_effect=lambda p: True if str(p) == custom_mount_str else real_ismount(p),
            ):
                removed = ns_clean["_cleanup_content_root"]()
            self.assertEqual(
                set(removed),
                {
                    "mahjong_cnn_bundle.zip",
                    "data_set.zip",
                    "rclone.conf",
                    "mahjong_cnn_work",
                    "mahjong_cnn_outputs.zip",
                    "sample_data",
                    "stale.txt",
                },
            )
            self.assertEqual({p.name for p in clean_root.iterdir()}, {"drive", "custom_mount"})
            self.assertTrue((clean_root / "drive" / "MyDrive" / "keep.txt").is_file())

            # .git safety guard: preserves repo files and only cleans known staging artifacts
            git_root = tmp / "cleanup_git_guard"
            (git_root / ".git").mkdir(parents=True)
            (git_root / "README.md").write_text("keep repo file", encoding="utf-8")
            (git_root / "mahjong_cnn_bundle.zip").write_bytes(b"stale_bundle")
            (git_root / "data_set.zip").write_bytes(b"stale_ds")
            (git_root / "rclone.conf").write_bytes(b"[gdrive]\n")
            (git_root / "mahjong_cnn_work").mkdir()
            (git_root / "mahjong_cnn_work" / "old.log").write_text("old", encoding="utf-8")
            (git_root / "mahjong_cnn_outputs.zip").write_bytes(b"old_out")
            ns_git = _load_cleanup_helpers(git_root)
            removed_git = ns_git["_cleanup_content_root"]()
            self.assertEqual(
                set(removed_git),
                {
                    "mahjong_cnn_work",
                    "mahjong_cnn_outputs.zip",
                    "mahjong_cnn_bundle.zip",
                    "data_set.zip",
                    "rclone.conf",
                },
            )
            self.assertTrue((git_root / "README.md").is_file())
            self.assertTrue((git_root / ".git").is_dir())
            self.assertFalse((git_root / "data_set.zip").exists())
            self.assertFalse((git_root / "rclone.conf").exists())
            self.assertFalse((git_root / "mahjong_cnn_bundle.zip").exists())

    def test_notebook_cell3_dataset_zip_helpers_cleanup_and_cell4_no_synthetic_board(self) -> None:
        nb_path = VISION_DIR / "colab_train_cnn.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        # Cell 1 (index 1, environment setup): pure pre-upload /content cleanup (no per-mode whitelist)
        cell1_src = "".join(nb["cells"][1]["source"])
        cell1_tree = ast.parse(cell1_src, filename="colab_cell_1.py")
        self.assertIn("_cleanup_content_root", cell1_src)
        self.assertIn("os.path.ismount", cell1_src)
        self.assertIn('entry.name == "drive"', cell1_src)
        self.assertIn('".git"', cell1_src)

        # Cell 2 (index 2, Drive mount + dataset extraction): strict lookup, no per-mode cleanup whitelist
        cell2_src = "".join(nb["cells"][2]["source"])
        tree = ast.parse(cell2_src, filename="colab_cell_2.py")
        self.assertIn("_extract_dataset_zip", cell2_src)
        self.assertIn("_resolve_drive_dataset_zip", cell2_src)
        self.assertNotIn("_cleanup_content_root", cell2_src)
        self.assertIn("copyto", cell2_src)
        self.assertNotIn("_build_drive_dataset_zip_candidates", cell2_src)
        self.assertNotIn("_build_drive_dataset_dir_candidates", cell2_src)
        self.assertNotIn("zf.extractall(", cell2_src)

        # Cell 3 (index 3) must parse cleanly, NOT import synthetic_board, and inspect real tile/ & table/ datasets
        cell3_src = "".join(nb["cells"][3]["source"])
        ast.parse(cell3_src, filename="colab_cell_3.py")
        self.assertNotIn("synthetic_board", cell3_src)
        self.assertNotIn("generate_synthetic_board", cell3_src)
        self.assertIn("scan_tile_dataset", cell3_src)
        self.assertIn("scan_table_dataset", cell3_src)

        # Extract helper defs from Cell 1 (excluding `import torch` which is Colab-only) and runtime-test pure pre-upload cleanup
        c1_helper_nodes = [
            node
            for node in cell1_tree.body
            if isinstance(node, ast.FunctionDef)
            or (
                isinstance(node, (ast.Import, ast.ImportFrom))
                and not (isinstance(node, ast.Import) and any(a.name == "torch" for a in node.names))
            )
        ]
        c1_ns: dict = {
            "BUNDLE_NAME": "mahjong_cnn_bundle.zip",
            "DATASET_ZIP_NAME": "data_set.zip",
        }
        exec(compile(ast.Module(body=c1_helper_nodes, type_ignores=[]), "cell1_helpers.py", "exec"), c1_ns)

        # Extract imports + function defs from Cell 2 (index 2) and runtime-test them
        helper_nodes = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        ]
        helper_mod = ast.Module(body=helper_nodes, type_ignores=[])
        ns: dict = {
            "IMAGE_EXTENSIONS": start_training.IMAGE_EXTENSIONS,
            "BUNDLE_NAME": "mahjong_cnn_bundle.zip",
            "DATASET_ZIP_NAME": "data_set.zip",
            "RCLONE_CONFIG_PATH": "/content/rclone.conf",
            "DRIVE_MOUNT_ROOT": Path("/content/drive"),
            "MYDRIVE_ROOT": Path("/content/drive/MyDrive"),
        }
        exec(compile(helper_mod, "cell2_helpers.py", "exec"), ns)

        self.assertEqual(ns["_normalize_mount_method"]("drive_mount"), "drive_mount")
        self.assertEqual(ns["_normalize_mount_method"]("gdrive"), "gdrive")
        self.assertEqual(ns["_normalize_mount_method"]("none"), "none")
        with self.assertRaises(ValueError):
            ns["_normalize_mount_method"]("rclone")

        self.assertEqual(
            ns["_resolve_drive_path"]("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
        )
        self.assertEqual(
            ns["_resolve_drive_path"]("MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            Path("/content/drive/MyDrive/mahjongsoul-WhatShould-I-Play/data_set.zip"),
        )
        self.assertEqual(
            ns["_resolve_drive_path"]("AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
            Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
        )
        self.assertEqual(
            ns["_resolve_drive_dataset_zip"](Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play")),
            Path("/content/drive/MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip"),
        )
        self.assertEqual(
            ns["_resolve_drive_dataset_zip"](Path("/content/drive/MyDrive/AI/custom.zip")),
            Path("/content/drive/MyDrive/AI/custom.zip"),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png = _build_minimal_png_bytes()

            # Pure pre-upload cleanup in Cell 1 wipes ALL stale files and preserves ONLY drive/ + active mountpoints
            nb_root = tmp / "nb_content"
            (nb_root / "drive" / "MyDrive").mkdir(parents=True)
            (nb_root / "mahjong_cnn_bundle.zip").write_bytes(b"stale_bundle")
            (nb_root / "data_set.zip").write_bytes(b"stale_ds")
            (nb_root / "rclone.conf").write_bytes(b"[gdrive]\n")
            (nb_root / "stale_dir").mkdir()
            (nb_root / "stale_dir" / "junk.txt").write_text("x", encoding="utf-8")
            c1_ns["ROOT_DIR"] = nb_root
            removed = c1_ns["_cleanup_content_root"]()
            self.assertEqual(
                set(removed),
                {"mahjong_cnn_bundle.zip", "data_set.zip", "rclone.conf", "stale_dir"},
            )
            self.assertEqual({p.name for p in nb_root.iterdir()}, {"drive"})

            # .git safety guard in Cell 1
            nb_git = tmp / "nb_git"
            (nb_git / ".git").mkdir(parents=True)
            (nb_git / "README.md").write_text("keep", encoding="utf-8")
            (nb_git / "data_set.zip").write_bytes(b"stale")
            c1_ns["ROOT_DIR"] = nb_git
            removed_git = c1_ns["_cleanup_content_root"]()
            self.assertEqual(removed_git, ["data_set.zip"])
            self.assertTrue((nb_git / "README.md").is_file())

            good_zip = tmp / "ds.zip"
            with zipfile.ZipFile(good_zip, "w") as zf:
                zf.writestr("0m/red5.png", png)
                zf.writestr("data_set/1p/onep.png", png)
                zf.writestr("vision_training/data_set/bad/bg.png", png)
            dest = tmp / "out"
            ns["_extract_dataset_zip"](good_zip, dest)
            self.assertEqual(ns["_count_dataset_stats"](dest), (3, 3))

            dest_tile = tmp / "out_tile"
            tile_zip = tmp / "ds_tile.zip"
            with zipfile.ZipFile(tile_zip, "w") as zf:
                zf.writestr("tile/0m/red5.png", png)
                zf.writestr("data_set/tile/1p/onep.png", png)
                zf.writestr("vision_training/data_set/tile/bad/bg.png", png)
                zf.writestr("table/ignored.png", png)
                zf.writestr("table/ignored_boxes.txt", b"0,0,5,5\n")
            ns["_extract_dataset_zip"](tile_zip, dest_tile)
            self.assertTrue((dest_tile / "table" / "ignored.png").is_file())
            self.assertTrue((dest_tile / "table" / "ignored_boxes.txt").is_file())
            self.assertEqual(ns["_count_dataset_files"](dest_tile), 5)
            self.assertEqual(ns["_count_dataset_stats"](dest_tile), (3, 3))

            evil_zip = tmp / "evil.zip"
            with zipfile.ZipFile(evil_zip, "w") as zf:
                zf.writestr("data_set/../../escape.png", b"bad")
            with self.assertRaises(ValueError):
                ns["_extract_dataset_zip"](evil_zip, tmp / "evil_out")

    def test_run_remote_tests_flag_runs_tests_only_and_skips_training(self) -> None:
        self.assertFalse(start_training.parse_args([]).run_remote_tests)
        self.assertTrue(start_training.parse_args(["--run-remote-tests"]).run_remote_tests)
        with mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                start_training.parse_args(["--skip-remote-tests"])

        err_local = io.StringIO()
        with mock.patch.object(sys, "stderr", err_local):
            rc_local = start_training.main(["--target", "local", "--run-remote-tests"])
        self.assertEqual(rc_local, 1)
        self.assertIn("--run-remote-tests", err_local.getvalue())

        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="Ran 14 tests\nOK\n")
        state = _MockColabState(ws.port)
        state.assembled_files.pop("content/mahjong_cnn_outputs.zip", None)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "tile_001.png").write_bytes(_build_minimal_png_bytes())
                build_dir = tmp / "build"
                out_dir = tmp / "outputs"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc = start_training.main(
                            [
                                "--run-remote-tests",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(build_dir),
                                "--output-dir",
                                str(out_dir),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc, 0)
                    self.assertIn("content/mahjong_cnn_bundle.zip", state.assembled_files)
                    self.assertIn("content/data_set.zip", state.assembled_files)
                    self.assertIn("RUN_REMOTE_TESTS = True", ws.received_code)
                    self.assertIn("skipping training", out_buf.getvalue().lower())
                    self.assertFalse((out_dir / "tile_cnn.onnx").exists())
                    self.assertFalse((build_dir / "mahjong_cnn_outputs.zip").exists())
                    self.assertIn("runtimes/rt-created", state.deleted_runtimes)

                    state.deleted_runtimes.clear()
                    state.op_polls = 0
                    ws.fail_execution = True
                    with self.assertRaises(start_training.ColabApiError):
                        start_training.run_colab_rest_training(
                            bundle_path=build_dir / "mahjong_cnn_bundle.zip",
                            build_dir=build_dir,
                            output_dir=out_dir,
                            config_path=None,
                            stage="all",
                            access_token="tok-ok",
                            api_base_url=f"http://127.0.0.1:{srv.server_port}",
                            run_remote_tests=True,
                            timeout=10.0,
                        )
                    self.assertEqual(state.deleted_runtimes, ["runtimes/rt-created"])
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_run_colab_rest_training_gdrive_uploads_config_and_skips_local_dataset_dir(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="Mounted ok\n")
        state = _MockColabState(ws.port)
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                missing_data = tmp / "nonexistent_local_data_dir"
                build_dir = tmp / "build"
                out_dir = tmp / "outputs"
                rclone_cfg = tmp / "rclone.conf"
                rclone_bytes = b"[gdrive]\ntype = drive\nscope = drive\ntoken = {\"access_token\":\"x\"}\n"
                rclone_cfg.write_bytes(rclone_bytes)

                # Invalid remote name inside rclone.conf fails fast before provisioning runtime
                err_buf = io.StringIO()
                with mock.patch.object(sys, "stderr", err_buf):
                    rc_bad = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "tile",
                            "--data-dir",
                            str(missing_data),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--drive-mount-method",
                            "gdrive",
                            "--rclone-remote",
                            "missing_remote",
                            "--rclone-config",
                            str(rclone_cfg),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc_bad, 1)
                self.assertIn("missing_remote", err_buf.getvalue())
                self.assertEqual(state.created_runtimes, [])

                # Valid rclone.conf works even if local data_dir does not exist, uploads rclone.conf,
                # never builds data_set.zip, and patches script with DRIVE_MOUNT_METHOD = 'gdrive'
                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    rc_ok = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "tile",
                            "--data-dir",
                            str(missing_data),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--drive-mount-method",
                            "gdrive",
                            "--rclone-remote",
                            "gdrive",
                            "--rclone-config",
                            str(rclone_cfg),
                            "--drive-data-dir",
                            "MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip",
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc_ok, 0)
                self.assertFalse((build_dir / "data_set.zip").exists())
                self.assertEqual(state.assembled_files.get("content/rclone.conf"), rclone_bytes)
                self.assertNotIn("content/data_set.zip", state.assembled_files)
                self.assertIn("DRIVE_MOUNT_METHOD = 'gdrive'", ws.received_code)
                self.assertIn("RCLONE_REMOTE = 'gdrive'", ws.received_code)
                self.assertIn(
                    "DRIVE_DATA_DIR = 'MyDrive/AI/mahjongsoul-WhatShould-I-Play/data_set.zip'",
                    ws.received_code,
                )
                self.assertIn("TRAIN_CONFIG = 'vision_training/configs/gpu_100epochs.json'", ws.received_code)
                self.assertEqual((out_dir / "tile_cnn.onnx").read_bytes(), b"FAKE_ONNX_MODEL")
                self.assertIn("runtimes/rt-created", state.deleted_runtimes)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_config_required_validation_and_external_config_passthrough(self) -> None:
        # Missing --config fails fast for normal launch and --target local (but NOT --package-only)
        for argv in ([], ["--target", "local"]):
            err_buf = io.StringIO()
            with mock.patch.object(sys, "stderr", err_buf):
                rc = start_training.main(argv)
            self.assertEqual(rc, 1)
            self.assertIn("--config", err_buf.getvalue())

        # Invalid --stage fails fast with clear error
        err_stage = io.StringIO()
        with mock.patch.object(sys, "stderr", err_stage):
            rc_stage = start_training.main(
                [
                    "--package-only",
                    "--config",
                    "vision_training/configs/gpu_100epochs.json",
                    "--stage",
                    "tile,unknown",
                ]
            )
        self.assertEqual(rc_stage, 1)
        self.assertIn("Unsupported stage", err_stage.getvalue())

        # All built-in configs must validate for all stages and comma-separated subsets
        for cfg_name in (
            "gpu_100epochs.json",
            "tpu_100epochs.json",
            "keepalive_detector_5epochs.json",
        ):
            cfg_path = VISION_DIR / "configs" / cfg_name
            for stage in ("all", "tile", "detector", "locator", "tile,locator", "locator,tile"):
                start_training.validate_training_config(cfg_path, stage=stage)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_dir = tmp / "data_set"
            (data_dir / "1m").mkdir(parents=True)
            (data_dir / "1m" / "tile_001.png").write_bytes(_build_minimal_png_bytes())
            build_dir = tmp / "build"

            # Incomplete config fails fast with missing parameter error
            incomplete_cfg = tmp / "incomplete.json"
            incomplete_cfg.write_text(json.dumps({"epochs_tile": 2}), encoding="utf-8")
            err_bad = io.StringIO()
            with mock.patch.object(sys, "stderr", err_bad):
                rc_bad = start_training.main(
                    [
                        "--package-only",
                        "--config",
                        str(incomplete_cfg),
                        "--data-dir",
                        str(data_dir),
                        "--build-dir",
                        str(build_dir),
                    ]
                )
            self.assertEqual(rc_bad, 1)
            self.assertIn("Missing required training parameter", err_bad.getvalue())

            # Locator-only config passes --stage locator and fails --stage all (no boards_per_epoch / val_boards)
            locator_cfg = tmp / "locator_only.json"
            locator_cfg.write_text(
                json.dumps(
                    {
                        "epochs_locator": 4,
                        "locator_batch_size": 8,
                        "lr": 0.001,
                        "seed": 42,
                        "device": "auto",
                        "precision": "auto",
                        "num_workers": 0,
                        "export_onnx": True,
                    }
                ),
                encoding="utf-8",
            )
            start_training.validate_training_config(locator_cfg, stage="locator")
            with self.assertRaises(ValueError):
                start_training.validate_training_config(locator_cfg, stage="all")

            # Invalid precision in config fails fast before launching
            bad_prec_cfg = tmp / "bad_precision.json"
            bad_prec_payload = json.loads((VISION_DIR / "configs" / "gpu_100epochs.json").read_text(encoding="utf-8"))
            bad_prec_payload["precision"] = "fp8"
            bad_prec_cfg.write_text(json.dumps(bad_prec_payload), encoding="utf-8")
            with self.assertRaises(ValueError) as bad_prec_ctx:
                start_training.validate_training_config(bad_prec_cfg, stage="all")
            self.assertIn("precision", str(bad_prec_ctx.exception))

            # External custom config + comma-separated stage subset is normalized & patched into notebook
            custom_cfg = tmp / "custom_exp.json"
            custom_payload = json.loads((VISION_DIR / "configs" / "gpu_100epochs.json").read_text(encoding="utf-8"))
            custom_payload["epochs_tile"] = 12
            custom_payload["epochs_locator"] = 7
            custom_cfg.write_text(json.dumps(custom_payload), encoding="utf-8")

            rc_ext = start_training.main(
                [
                    "--package-only",
                    "--config",
                    str(custom_cfg),
                    "--stage",
                    "locator,tile,locator",
                    "--data-dir",
                    str(data_dir),
                    "--build-dir",
                    str(build_dir),
                ]
            )
            self.assertEqual(rc_ext, 0)
            with zipfile.ZipFile(build_dir / "mahjong_cnn_bundle.zip", "r") as zf:
                names = set(zf.namelist())
                self.assertIn(start_training.EXTERNAL_BUNDLE_CONFIG_ARCNAME, names)
                packed_custom = json.loads(zf.read(start_training.EXTERNAL_BUNDLE_CONFIG_ARCNAME).decode("utf-8"))
                self.assertEqual(packed_custom["epochs_tile"], 12)
                self.assertEqual(packed_custom["epochs_locator"], 7)
            nb_blob = "\n".join(
                "".join(c.get("source", []))
                for c in json.loads((build_dir / "colab_train_cnn.ipynb").read_text(encoding="utf-8")).get("cells", [])
                if c.get("cell_type") == "code"
            )
            self.assertIn(
                f'TRAIN_CONFIG = "{start_training.EXTERNAL_BUNDLE_CONFIG_ARCNAME}"',
                nb_blob,
            )
            self.assertIn('STAGE = "tile,locator"', nb_blob)

            # Remote script normalizes comma-separated stage subsets in canonical order
            remote_script = start_training.build_remote_training_script(
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="locator,tile",
            )
            ast.parse(remote_script, filename="remote_subset.py")
            self.assertIn("STAGE = 'tile,locator'", remote_script)
            self.assertNotIn("--sample-screenshot", remote_script)
            self.assertNotIn("sample_game.png", remote_script)

            # Local training forwards --config and normalized --stage directly to train_cnn.py
            # and MUST NOT walk data_dir or package data_set.zip
            local_build_dir = tmp / "build_local"
            with mock.patch("vision_training.start_training.importlib.util.find_spec", return_value=object()), mock.patch(
                "vision_training.start_training.subprocess.run"
            ) as mock_run, mock.patch(
                "vision_training.start_training.collect_dataset_files",
                side_effect=AssertionError("collect_dataset_files must not be called for --target local"),
            ), mock.patch(
                "vision_training.start_training.build_dataset_zip",
                side_effect=AssertionError("build_dataset_zip must not be called for --target local"),
            ):
                mock_run.return_value = mock.Mock(returncode=0)
                rc_loc = start_training.main(
                    [
                        "--target",
                        "local",
                        "--config",
                        str(custom_cfg),
                        "--stage",
                        "locator,tile",
                        "--data-dir",
                        str(data_dir),
                        "--build-dir",
                        str(local_build_dir),
                    ]
                )
            self.assertEqual(rc_loc, 0)
            self.assertFalse((local_build_dir / "data_set.zip").exists())
            called_cmd = mock_run.call_args[0][0]
            self.assertIn("--config", called_cmd)
            self.assertEqual(called_cmd[called_cmd.index("--config") + 1], str(custom_cfg))
            self.assertEqual(called_cmd[called_cmd.index("--stage") + 1], "tile,locator")
            self.assertNotIn("--sample-screenshot", called_cmd)

    def test_unified_accelerator_exact_colab_names_and_tpu_specs(self) -> None:
        # --variant flag must no longer exist; GPU/TPU/CPU share --accelerator
        with mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                start_training.parse_args(["--variant", "TPU"])

        self.assertEqual(start_training.parse_args([]).accelerator, "T4")
        self.assertEqual(start_training.parse_args(["--accelerator", "V5E1"]).accelerator, "V5E1")
        self.assertEqual(start_training.parse_args(["--accelerator", "V6E1"]).accelerator, "V6E1")

        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        state.specs_payload.extend(
            [
                {"key": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}, "eligible": True},
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
            ]
        )
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            client = start_training.ColabRestClient(
                access_token="oauth-abc",
                base_url=f"http://127.0.0.1:{srv.server_port}",
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="V5E1"),
                {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="v5e1"),
                {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="V6E1"),
                {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"},
            )
            self.assertEqual(
                client.select_runtime_spec(accelerator="G4"),
                {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            )

            # Aliases and partial prefixes must be rejected cleanly
            for bad_alias in ("v5e-1", "V5E_1", "v6e-1", "TPU_V5E1", "v2-8", "V2_8", "v5e"):
                with self.assertRaises(start_training.ColabApiError):
                    client.select_runtime_spec(accelerator=bad_alias)

            # AUTO prefers V5E1 when only TPU specs are eligible, and falls back to future TPU names
            state.specs_payload = [
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
            ]
            self.assertEqual(
                client.select_runtime_spec(accelerator="AUTO"),
                {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
            )
            state.specs_payload = [
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V7E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
            ]
            self.assertEqual(
                client.select_runtime_spec(accelerator="AUTO"),
                {"variant": "VARIANT_TPU", "accelerator": "V7E1", "shape": "SHAPE_STANDARD"},
            )
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_tpu_notebook_patching_remote_script_and_end_to_end_rest(self) -> None:
        template = VISION_DIR / "colab_train_cnn.ipynb"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tpu_nb = tmp / "tpu.ipynb"
            start_training.patch_colab_notebook(
                template,
                tpu_nb,
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="all",
                accelerator="V6E1",
            )
            tpu_meta = json.loads(tpu_nb.read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(tpu_meta.get("accelerator"), "TPU")
            self.assertNotIn("gpuType", tpu_meta.get("colab", {}))

            cpu_nb = tmp / "cpu.ipynb"
            start_training.patch_colab_notebook(
                template,
                cpu_nb,
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="all",
                accelerator="NONE",
            )
            cpu_meta = json.loads(cpu_nb.read_text(encoding="utf-8"))["metadata"]
            self.assertNotIn("accelerator", cpu_meta)
            self.assertNotIn("gpuType", cpu_meta.get("colab", {}))

            gpu_nb = tmp / "gpu.ipynb"
            start_training.patch_colab_notebook(
                template,
                gpu_nb,
                config_path="vision_training/configs/gpu_100epochs.json",
                stage="all",
                accelerator="L4",
            )
            gpu_meta = json.loads(gpu_nb.read_text(encoding="utf-8"))["metadata"]
            self.assertEqual(gpu_meta.get("accelerator"), "GPU")
            self.assertEqual(gpu_meta.get("colab", {}).get("gpuType"), "L4")

        tpu_script = start_training.build_remote_training_script(
            config_path="vision_training/configs/gpu_100epochs.json",
            stage="all",
            runtime_variant="TPU",
        )
        ast.parse(tpu_script, filename="remote_tpu.py")
        self.assertIn("RUNTIME_VARIANT = 'TPU'", tpu_script)
        self.assertIn("torch_tpu", tpu_script)
        self.assertIn("torch_xla", tpu_script)
        self.assertIn("Aborting instead of silently training on CPU", tpu_script)
        self.assertIn("TPU_PROBE_RESULT:", tpu_script)
        self.assertNotIn("torch.tpu.is_available", tpu_script)
        self.assertIn('"--device", "tpu"', tpu_script)
        self.assertIn("opencv-python-headless", tpu_script)
        self.assertIn("matplotlib", tpu_script)
        self.assertIn("importlib.import_module", tpu_script)
        nb_cells = json.loads(template.read_text(encoding="utf-8")).get("cells", [])
        cell2_src = "".join(nb_cells[1].get("source", []))
        self.assertIn("opencv-python-headless", cell2_src)
        self.assertIn("matplotlib", cell2_src)

        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="TPU done\n")
        state = _MockColabState(ws.port)
        state.specs_payload.extend(
            [
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
                {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"}, "eligible": True},
            ]
        )
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                build_dir = tmp / "build"
                out_dir = tmp / "out"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    rc = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "all",
                            "--accelerator",
                            "V6E1",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(
                    state.created_runtime_bodies[-1]["runtimeSpec"],
                    {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"},
                )
                self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                self.assertIn("runtimes/rt-created", state.deleted_runtimes)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_wait_cli_defaults_validation_and_error_classification(self) -> None:
        default_args = start_training.parse_args([])
        self.assertEqual(default_args.wait_interval, 3.0)
        self.assertEqual(default_args.wait_retries, 99)

        custom_args = start_training.parse_args(["--wait-interval", "12.5", "--wait-retries", "0"])
        self.assertEqual(custom_args.wait_interval, 12.5)
        self.assertEqual(custom_args.wait_retries, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            for bad_flag in (["--wait-retries", "-1"], ["--wait-interval", "-5"], ["--wait-interval", "nan"]):
                err_buf = io.StringIO()
                with mock.patch.object(sys, "stderr", err_buf):
                    rc = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--build-dir",
                            str(tmp / "unused_build"),
                            *bad_flag,
                        ]
                    )
                self.assertEqual(rc, 1)
                self.assertIn("ERROR:", err_buf.getvalue())
                self.assertFalse((tmp / "unused_build").exists())

        with self.assertRaises(ValueError):
            start_training.provision_runtime_with_wait(
                mock.Mock(), {"accelerator": "V6E1"}, wait_retries=-1
            )
        with self.assertRaises(ValueError):
            start_training.provision_runtime_with_wait(
                mock.Mock(), {"accelerator": "V6E1"}, wait_interval=float("inf")
            )

        retryable_cases = (
            start_training.ColabApiError("Operation 'op' failed: context deadline exceeded", status_code=4),
            start_training.ColabApiError("CreateAssignment: generic::resource_exhausted", status_code=8),
            start_training.ColabApiError("HTTP 429", status_code=429, detail="no backend available"),
            start_training.ColabApiError("HTTP 503", status_code=503, detail="service unavailable"),
            start_training.ColabApiError("HTTP 504", status_code=504, detail="gateway timeout"),
            start_training.ColabApiError("HTTP 408", status_code=408, detail="request timeout"),
            start_training.ColabApiError("HTTP 400", status_code=400, detail="No instance available for V6E1"),
            start_training.ColabApiError("Timed out waiting for operation 'op' after 300s."),
            start_training.ColabApiError("Timed out calling Colab REST API POST /v1beta/runtimes: timed out"),
        )
        for exc in retryable_cases:
            self.assertTrue(
                start_training.is_retryable_provisioning_error(exc),
                msg=f"Expected retryable: {exc!r} status={exc.status_code} detail={exc.detail!r}",
            )

        non_retryable_cases = (
            start_training.ColabApiError("HTTP 401", status_code=401, detail="unauthenticated"),
            start_training.ColabApiError("HTTP 403", status_code=403, detail="service unavailable"),
            start_training.ColabApiError("HTTP 404", status_code=404, detail="not found"),
            start_training.ColabApiError("HTTP 409", status_code=409, detail="already exists"),
            start_training.ColabApiError("HTTP 400", status_code=400, detail="Invalid runtimeSpec.accelerator"),
            start_training.ColabApiError("Permission denied", status_code=7, detail="unavailable"),
            start_training.ColabApiError("Unauthenticated", status_code=16),
            start_training.ColabApiError("Invalid argument", status_code=3),
        )
        for exc in non_retryable_cases:
            self.assertFalse(
                start_training.is_retryable_provisioning_error(exc),
                msg=f"Expected non-retryable: {exc!r} status={exc.status_code} detail={exc.detail!r}",
            )

    def test_provision_wait_retries_then_succeeds_end_to_end(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="Retry training ok\n")
        state = _MockColabState(ws.port)
        state.specs_payload.append(
            {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"}, "eligible": True}
        )
        state.create_runtime_responses = [
            (429, {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}}),
        ]
        state.op_outcomes = [
            {"error": {"code": 4, "message": "context deadline exceeded"}},
            {"ok": True},
        ]
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                build_dir = tmp / "build"
                out_dir = tmp / "outputs"

                sleep_calls: list[float] = []
                out_buf = io.StringIO()
                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ), mock.patch(
                    "vision_training.start_training.time.sleep",
                    side_effect=lambda secs: sleep_calls.append(secs),
                ), mock.patch.object(sys, "stdout", out_buf):
                    rc = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "detector",
                            "--accelerator",
                            "V6E1",
                            "--wait-interval",
                            "30",
                            "--wait-retries",
                            "5",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )

                self.assertEqual(rc, 0)
                self.assertEqual(sleep_calls, [30.0, 30.0])
                post_runtimes = [c for c in state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
                self.assertEqual(len(post_runtimes), 3)
                stdout_text = out_buf.getvalue()
                self.assertIn("[Wait 1/5]", stdout_text)
                self.assertIn("[Retry 1/5]", stdout_text)
                self.assertIn("[Wait 2/5]", stdout_text)
                self.assertIn("[Retry 2/5]", stdout_text)
                self.assertIn("Retry training ok", stdout_text)
                self.assertTrue((out_dir / "tile_cnn.onnx").is_file())
                self.assertIn("runtimes/rt-created", state.deleted_runtimes)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_provision_runtime_with_wait_on_attempt_callback(self) -> None:
        mock_client = mock.Mock()
        mock_client.create_runtime.side_effect = [
            start_training.ColabApiError("CreateAssignment: generic::resource_exhausted", status_code=429),
            start_training.ColabApiError("Operation 'op' failed: context deadline exceeded", status_code=4),
            {"name": "runtimes/rt-cb-1", "state": "RUNNING"},
        ]
        attempts: list[tuple[int, int]] = []
        runtime = start_training.provision_runtime_with_wait(
            mock_client,
            {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
            wait_interval=0.0,
            wait_retries=2,
            sleep_fn=lambda _secs: None,
            on_attempt=lambda attempt, total: attempts.append((attempt, total)),
        )
        self.assertEqual(runtime["name"], "runtimes/rt-cb-1")
        self.assertEqual(attempts, [(1, 3), (2, 3), (3, 3)])

    def test_provision_wait_exhausted_and_non_retryable_exit_behavior(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        state.specs_payload.append(
            {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1", "shape": "SHAPE_STANDARD"}, "eligible": True}
        )
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                build_dir = tmp / "build"
                out_dir = tmp / "outputs"

                # 1) Exhausted retries (--wait-retries 3) sleeps 3 times, tries 4 times, exits 1 with same error format
                state.op_outcomes = [{"error": {"code": 4, "message": "context deadline exceeded"}} for _ in range(4)]
                sleep_calls_retry: list[float] = []
                err_retry = io.StringIO()
                with mock.patch(
                    "vision_training.start_training.time.sleep",
                    side_effect=lambda secs: sleep_calls_retry.append(secs),
                ), mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", err_retry):
                    rc_retry = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "detector",
                            "--accelerator",
                            "V6E1",
                            "--wait-interval",
                            "30",
                            "--wait-retries",
                            "3",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc_retry, 1)
                self.assertEqual(sleep_calls_retry, [30.0, 30.0, 30.0])
                post_calls_retry = [c for c in state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
                self.assertEqual(len(post_calls_retry), 4)
                self.assertIn("failed: context deadline exceeded", err_retry.getvalue())

                # 2) Single attempt (--wait-retries 0) matches exit code and error format
                state.calls.clear()
                state.op_outcomes = [{"error": {"code": 4, "message": "context deadline exceeded"}}]
                sleep_calls_once: list[float] = []
                err_once = io.StringIO()
                with mock.patch(
                    "vision_training.start_training.time.sleep",
                    side_effect=lambda secs: sleep_calls_once.append(secs),
                ), mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", err_once):
                    rc_once = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "detector",
                            "--accelerator",
                            "V6E1",
                            "--wait-interval",
                            "30",
                            "--wait-retries",
                            "0",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc_once, 1)
                self.assertEqual(sleep_calls_once, [])
                post_calls_once = [c for c in state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
                self.assertEqual(len(post_calls_once), 1)
                self.assertIn("failed: context deadline exceeded", err_once.getvalue())

                # 3) Non-retryable HTTP 403 fails fast without waiting even with --wait-retries 50
                state.calls.clear()
                state.op_outcomes.clear()
                state.create_runtime_responses = [
                    (403, {"error": {"code": 403, "message": "Permission denied for resource"}}),
                ]
                sleep_calls_403: list[float] = []
                err_403 = io.StringIO()
                with mock.patch(
                    "vision_training.start_training.time.sleep",
                    side_effect=lambda secs: sleep_calls_403.append(secs),
                ), mock.patch.object(sys, "stdout", io.StringIO()), mock.patch.object(sys, "stderr", err_403):
                    rc_403 = start_training.main(
                        [
                            "--config",
                            "vision_training/configs/gpu_100epochs.json",
                            "--stage",
                            "detector",
                            "--accelerator",
                            "V6E1",
                            "--wait-retries",
                            "50",
                            "--data-dir",
                            str(data_dir),
                            "--build-dir",
                            str(build_dir),
                            "--output-dir",
                            str(out_dir),
                            "--access-token",
                            "tok-ok",
                            "--api-base-url",
                            f"http://127.0.0.1:{srv.server_port}",
                        ]
                    )
                self.assertEqual(rc_403, 1)
                self.assertEqual(sleep_calls_403, [])
                post_calls_403 = [c for c in state.calls if c[0] == "POST" and c[1] == "/v1beta/runtimes"]
                self.assertEqual(len(post_calls_403), 1)
                self.assertIn("HTTP 403", err_403.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_rest_client_refreshes_oauth_token_on_401_and_guards_repeat(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        state.force_401_for_tokens.add("stale-oauth-tok")
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            refresh_calls = 0

            def refresh_fn() -> str:
                nonlocal refresh_calls
                refresh_calls += 1
                return "fresh-oauth-tok"

            client = start_training.ColabRestClient(
                access_token="stale-oauth-tok",
                base_url=f"http://127.0.0.1:{srv.server_port}",
                token_refresher=refresh_fn,
            )
            sub = client.get_subscription()
            self.assertEqual(sub["subscriptionTier"], "SUBSCRIPTION_TIER_PRO")
            self.assertEqual(refresh_calls, 1)
            self.assertEqual(client.access_token, "fresh-oauth-tok")

            # Returning the same stale token must not loop and must raise HTTP 401
            same_client = start_training.ColabRestClient(
                access_token="stale-oauth-tok",
                base_url=f"http://127.0.0.1:{srv.server_port}",
                token_refresher=lambda: "stale-oauth-tok",
            )
            with self.assertRaises(start_training.ColabApiError) as ctx:
                same_client.get_subscription()
            self.assertEqual(ctx.exception.status_code, 401)
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_extract_runtime_variant_variants_and_inference(self) -> None:
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1"}}
            ),
            "TPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"runtimeSpec": {"key": {"variant": "VARIANT_TPU", "accelerator": "V6E1"}}}
            ),
            "TPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"spec": {"accelerator": "V5E1"}}
            ),
            "TPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"key": {"accelerator": "V6E1"}}
            ),
            "TPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"runtimeSpec": {"accelerator": "NONE"}}
            ),
            "CPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"spec": {"variant": "VARIANT_CPU", "accelerator": "NONE"}}
            ),
            "CPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"runtimeSpec": {"accelerator": "V100"}}
            ),
            "GPU",
        )
        self.assertEqual(
            start_training._extract_runtime_variant(
                {"variant": "VARIANT_UNSPECIFIED", "accelerator": "V5E1"}
            ),
            "TPU",
        )
        self.assertEqual(start_training._extract_runtime_variant({}), "GPU")

    def test_existing_runtime_cli_validation_and_explicit_accelerator_tracking(self) -> None:
        default_args = start_training.parse_args([])
        self.assertIsNone(default_args.existing_runtime)
        self.assertEqual(default_args.accelerator, "T4")
        self.assertFalse(default_args.accelerator_explicit)

        explicit_t4 = start_training.parse_args(["--accelerator", "T4", "--existing-runtime", "auto"])
        self.assertEqual(explicit_t4.accelerator, "T4")
        self.assertTrue(explicit_t4.accelerator_explicit)
        self.assertEqual(explicit_t4.existing_runtime, "auto")

        explicit_v5e1 = start_training.parse_args(["--accelerator=V5E1"])
        self.assertEqual(explicit_v5e1.accelerator, "V5E1")
        self.assertTrue(explicit_v5e1.accelerator_explicit)

        # Conflicting --existing-runtime + --runtime-name fails fast
        err_conflict = io.StringIO()
        with mock.patch.object(sys, "stderr", err_conflict):
            rc_conflict = start_training.main(
                ["--existing-runtime", "runtimes/r-1", "--runtime-name", "runtimes/r-2"]
            )
        self.assertEqual(rc_conflict, 1)
        self.assertIn("--existing-runtime", err_conflict.getvalue())
        self.assertIn("--runtime-name", err_conflict.getvalue())

        # Empty --existing-runtime fails fast
        err_empty = io.StringIO()
        with mock.patch.object(sys, "stderr", err_empty):
            rc_empty = start_training.main(["--existing-runtime", "   "])
        self.assertEqual(rc_empty, 1)
        self.assertIn("--existing-runtime", err_empty.getvalue())

        # --existing-runtime or --runtime-name with --target local fails fast (when not --package-only)
        for bad_args in (
            ["--target", "local", "--existing-runtime", "runtimes/r-1"],
            ["--target", "local", "--runtime-name", "runtimes/r-1"],
        ):
            err_local = io.StringIO()
            with mock.patch.object(sys, "stderr", err_local):
                rc_local = start_training.main(bad_args)
            self.assertEqual(rc_local, 1)
            self.assertIn("--target colab", err_local.getvalue())

        # Direct call to run_colab_rest_training with both existing_runtime and runtime_name raises ValueError
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(ValueError):
                start_training.run_colab_rest_training(
                    bundle_path=tmp / "b.zip",
                    build_dir=tmp / "build",
                    output_dir=tmp / "out",
                    config_path="vision_training/configs/gpu_100epochs.json",
                    stage="tile",
                    runtime_name="runtimes/r-1",
                    existing_runtime="runtimes/r-2",
                )

            # --package-only with --target local and --existing-runtime is still allowed
            data_dir = tmp / "data_set"
            (data_dir / "1m").mkdir(parents=True)
            (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
            with mock.patch.object(sys, "stdout", io.StringIO()):
                rc_pkg = start_training.main(
                    [
                        "--target",
                        "local",
                        "--package-only",
                        "--existing-runtime",
                        "runtimes/r-1",
                        "--config",
                        "vision_training/configs/gpu_100epochs.json",
                        "--data-dir",
                        str(data_dir),
                        "--build-dir",
                        str(tmp / "build_pkg"),
                    ]
                )
            self.assertEqual(rc_pkg, 0)

    def test_existing_runtime_name_and_bare_id_tpu_success_and_failure_never_deleted(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="TPU existing ok\n")
        state = _MockColabState(ws.port)
        state.runtime_details["runtimes/r-123"] = {
            "runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
        }
        state.runtime_details["runtimes/r-bare"] = {
            "spec": {"key": {"accelerator": "V5E1", "shape": "SHAPE_STANDARD"}},
        }
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                build_dir = tmp / "build"
                out_dir = tmp / "outputs"

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    # 1) Full resource name runtimes/r-123 on success
                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "runtimes/r-123",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(build_dir),
                                "--output-dir",
                                str(out_dir),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc, 0)
                    self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                    self.assertEqual(state.created_runtimes, [])
                    self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                    self.assertFalse(any(p == "/v1beta/runtimespecs" for _, p, _ in state.calls))
                    self.assertEqual(state.deleted_runtimes, [])
                    self.assertEqual(state.deleted_sessions, ["sess-1"])
                    self.assertIn(
                        "Keeping externally managed Colab runtime alive: runtimes/r-123 "
                        "(release via vision_training/colab_runtime_manager.py release runtimes/r-123)",
                        out_buf.getvalue(),
                    )
                    self.assertTrue((out_dir / "tile_cnn.onnx").is_file())

                    # 2) Bare runtime ID r-bare on execution failure: STILL never deletes runtime!
                    state.calls.clear()
                    state.deleted_runtimes.clear()
                    state.deleted_sessions.clear()
                    ws.fail_execution = True
                    ws.fail_on_substring = "train_cnn.py"
                    out_fail = io.StringIO()
                    err_fail = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_fail), mock.patch.object(sys, "stderr", err_fail):
                        rc_fail = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "r-bare",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(build_dir),
                                "--output-dir",
                                str(out_dir),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_fail, 1)
                    self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                    self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                    self.assertFalse(any(p == "/v1beta/runtimespecs" for _, p, _ in state.calls))
                    self.assertEqual(state.deleted_runtimes, [])
                    self.assertEqual(state.deleted_sessions, ["sess-1"])
                    self.assertIn(
                        "Keeping externally managed Colab runtime alive: runtimes/r-bare "
                        "(release via vision_training/colab_runtime_manager.py release runtimes/r-bare)",
                        out_fail.getvalue(),
                    )

                    # 3) Legacy --runtime-name also never deletes on failure and logs keep message
                    state.deleted_runtimes.clear()
                    state.deleted_sessions.clear()
                    out_legacy = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_legacy), mock.patch.object(sys, "stderr", io.StringIO()):
                        with self.assertRaises(start_training.ColabApiError):
                            start_training.run_colab_rest_training(
                                bundle_path=build_dir / "mahjong_cnn_bundle.zip",
                                build_dir=build_dir,
                                output_dir=out_dir,
                                config_path="vision_training/configs/gpu_100epochs.json",
                                stage="tile",
                                access_token="tok-ok",
                                api_base_url=f"http://127.0.0.1:{srv.server_port}",
                                runtime_name="runtimes/r-123",
                                keep_runtime=False,
                            )
                    self.assertEqual(state.deleted_runtimes, [])
                    self.assertEqual(state.deleted_sessions, ["sess-1"])
                    self.assertIn("Keeping externally managed Colab runtime alive: runtimes/r-123", out_legacy.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_resolve_existing_runtime_json_file_variants_and_errors(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1")
        state = _MockColabState(ws.port)
        state.runtime_details["runtimes/r-json-1"] = {
            "runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
        }
        state.runtime_details["runtimes/r-json-2"] = {}
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            client = start_training.ColabRestClient(
                access_token="tok-ok",
                base_url=f"http://127.0.0.1:{srv.server_port}",
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)

                # 1) Single dict JSON with "name" (as emitted by colab_runtime_manager.py acquire --out-file)
                single_dict_file = tmp / "acquired.json"
                single_dict_file.write_text(
                    json.dumps(
                        {
                            "name": "runtimes/r-json-1",
                            "runtime_id": "r-json-1",
                            "variant": "TPU",
                            "accelerator": "V5E1",
                        }
                    ),
                    encoding="utf-8",
                )
                rt1 = start_training.resolve_existing_runtime(client, str(single_dict_file))
                self.assertEqual(rt1["name"], "runtimes/r-json-1")
                self.assertIn("connectionInfo", rt1)
                self.assertEqual(start_training._extract_runtime_variant(rt1), "TPU")

                # 2) Single dict JSON with "runtime_id" fallback and fallback metadata preservation
                rid_only_file = tmp / "rid_only.json"
                rid_only_file.write_text(
                    json.dumps({"runtime_id": "r-json-2", "variant": "TPU", "accelerator": "V6E1"}),
                    encoding="utf-8",
                )
                rt2 = start_training.resolve_existing_runtime(client, str(rid_only_file))
                self.assertEqual(rt2["name"], "runtimes/r-json-2")
                self.assertEqual(start_training._extract_runtime_variant(rt2), "TPU")

                # 3) 1-element list JSON (as emitted by colab_runtime_manager.py list --out-file)
                one_list_file = tmp / "list_one.json"
                one_list_file.write_text(
                    json.dumps([{"name": "runtimes/r-json-1", "accelerator": "V5E1"}]),
                    encoding="utf-8",
                )
                rt3 = start_training.resolve_existing_runtime(client, str(one_list_file))
                self.assertEqual(rt3["name"], "runtimes/r-json-1")

                # 4) Wrapper dict {"runtimes": [...]} with 1 entry
                wrapper_one_file = tmp / "wrapper_one.json"
                wrapper_one_file.write_text(
                    json.dumps({"runtimes": [{"name": "runtimes/r-json-1", "accelerator": "V5E1"}]}),
                    encoding="utf-8",
                )
                rt4 = start_training.resolve_existing_runtime(client, str(wrapper_one_file))
                self.assertEqual(rt4["name"], "runtimes/r-json-1")

                # 5) Empty list JSON -> ColabApiError
                empty_list_file = tmp / "list_empty.json"
                empty_list_file.write_text("[]", encoding="utf-8")
                with self.assertRaises(start_training.ColabApiError) as empty_ctx:
                    start_training.resolve_existing_runtime(client, str(empty_list_file))
                self.assertIn("0 runtimes", str(empty_ctx.exception))

                # 6) Multi-element list JSON -> ColabApiError listing candidates
                multi_list_file = tmp / "list_multi.json"
                multi_list_file.write_text(
                    json.dumps(
                        [
                            {"name": "runtimes/r-a", "accelerator": "T4", "variant": "GPU"},
                            {"name": "runtimes/r-b", "accelerator": "V5E1", "variant": "TPU"},
                        ]
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(start_training.ColabApiError) as multi_ctx:
                    start_training.resolve_existing_runtime(client, str(multi_list_file))
                self.assertIn("runtimes/r-a", str(multi_ctx.exception))
                self.assertIn("runtimes/r-b", str(multi_ctx.exception))
                self.assertIn("V5E1", str(multi_ctx.exception))
                self.assertIn("--existing-runtime", str(multi_ctx.exception))

                # 7) Wrapper dict {"runtimes": [rt1, rt2]} -> ColabApiError listing candidates
                wrapper_multi_file = tmp / "wrapper_multi.json"
                wrapper_multi_file.write_text(
                    json.dumps(
                        {
                            "runtimes": [
                                {"name": "runtimes/r-x", "accelerator": "L4"},
                                {"name": "runtimes/r-y", "accelerator": "A100"},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                with self.assertRaises(start_training.ColabApiError) as wmulti_ctx:
                    start_training.resolve_existing_runtime(client, str(wrapper_multi_file))
                self.assertIn("runtimes/r-x", str(wmulti_ctx.exception))
                self.assertIn("runtimes/r-y", str(wmulti_ctx.exception))

                # 8) Missing .json file -> ColabApiError("Runtime info file not found: ...")
                missing_json = tmp / "missing_runtime.json"
                with self.assertRaises(start_training.ColabApiError) as missing_ctx:
                    start_training.resolve_existing_runtime(client, str(missing_json))
                self.assertIn("Runtime info file not found:", str(missing_ctx.exception))

                # 8b) Runtime missing connectionInfo -> ColabApiError
                state.runtime_details["runtimes/r-no-conn"] = {"_omit_connection_info": True}
                with self.assertRaises(start_training.ColabApiError) as noconn_ctx:
                    start_training.resolve_existing_runtime(client, "runtimes/r-no-conn")
                self.assertIn("connectionInfo", str(noconn_ctx.exception))

                # 9) End-to-end via main() with --existing-runtime <file.json>
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())
                state.calls.clear()
                state.deleted_runtimes.clear()
                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    out_buf = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_buf):
                        rc = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                str(single_dict_file),
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_json"),
                                "--output-dir",
                                str(tmp / "out_json"),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                self.assertEqual(rc, 0)
                self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                self.assertEqual(state.deleted_runtimes, [])
                self.assertIn("Keeping externally managed Colab runtime alive: runtimes/r-json-1", out_buf.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()

    def test_existing_runtime_auto_selection_filtering_and_errors(self) -> None:
        ws = _LoopbackKernelWsServer("proxy-tok-1", fail_execution=False, stdout_text="Auto existing ok\n")
        state = _MockColabState(ws.port)
        state.runtime_details["runtimes/r-tpu"] = {
            "runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
        }
        state.runtime_details["runtimes/r-gpu"] = {
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
        }
        srv = _make_mock_colab_server(state)
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            client = start_training.ColabRestClient(
                access_token="tok-ok",
                base_url=f"http://127.0.0.1:{srv.server_port}",
            )

            # 1) 0 active runtimes -> actionable error advising colab_runtime_manager.py acquire
            state.listed_runtimes = []
            with self.assertRaises(start_training.ColabApiError) as zero_ctx:
                start_training.resolve_existing_runtime(client, "auto")
            self.assertIn("colab_runtime_manager.py acquire", str(zero_ctx.exception))
            self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))

            # 2) Single active V5E1 TPU runtime (lacking connectionInfo in list_runtimes):
            #    --existing-runtime auto WITHOUT explicit --accelerator must NOT filter by default "T4"!
            state.listed_runtimes = [
                {
                    "name": "runtimes/r-tpu",
                    "runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1", "shape": "SHAPE_STANDARD"},
                }
            ]
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                data_dir = tmp / "data_set"
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())

                with mock.patch.object(
                    start_training.ColabJupyterClient,
                    "_ws_channels_url",
                    lambda self, k, s: f"ws://127.0.0.1:{ws.port}/api/kernels/{k}/channels?session_id={s}",
                ):
                    state.calls.clear()
                    state.deleted_runtimes.clear()
                    out_auto = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_auto):
                        rc_auto = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "AUTO",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_auto"),
                                "--output-dir",
                                str(tmp / "out_auto"),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_auto, 0)
                    self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                    self.assertTrue(any(m == "GET" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                    self.assertTrue(any(m == "GET" and p == "/v1beta/runtimes/r-tpu" for m, p, _ in state.calls))
                    self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                    self.assertEqual(state.deleted_runtimes, [])
                    self.assertIn("Keeping externally managed Colab runtime alive: runtimes/r-tpu", out_auto.getvalue())

                    # 3) Explicit --accelerator T4 with only V5E1 active -> 0 matches error (does NOT provision!)
                    state.calls.clear()
                    err_mismatch = io.StringIO()
                    with mock.patch.object(sys, "stderr", err_mismatch), mock.patch.object(sys, "stdout", io.StringIO()):
                        rc_mismatch = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "auto",
                                "--accelerator",
                                "T4",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_mismatch"),
                                "--output-dir",
                                str(tmp / "out_mismatch"),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_mismatch, 1)
                    self.assertIn("accelerator=T4", err_mismatch.getvalue())
                    self.assertIn("colab_runtime_manager.py acquire --accelerator T4", err_mismatch.getvalue())
                    self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))

                    # 4) Multiple active runtimes (T4 + V5E1):
                    #    a) Without explicit --accelerator -> ambiguous error listing both
                    state.listed_runtimes = [
                        {
                            "name": "runtimes/r-gpu",
                            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4"},
                        },
                        {
                            "name": "runtimes/r-tpu",
                            "runtimeSpec": {"variant": "VARIANT_TPU", "accelerator": "V5E1"},
                        },
                    ]
                    with self.assertRaises(start_training.ColabApiError) as ambig_ctx:
                        start_training.resolve_existing_runtime(client, "auto")
                    self.assertIn("runtimes/r-gpu", str(ambig_ctx.exception))
                    self.assertIn("T4", str(ambig_ctx.exception))
                    self.assertIn("runtimes/r-tpu", str(ambig_ctx.exception))
                    self.assertIn("V5E1", str(ambig_ctx.exception))

                    #    b) With explicit --accelerator V5E1 -> selects the unique V5E1 runtime!
                    state.calls.clear()
                    state.deleted_runtimes.clear()
                    out_v5e1 = io.StringIO()
                    with mock.patch.object(sys, "stdout", out_v5e1):
                        rc_v5e1 = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "auto",
                                "--accelerator",
                                "v5e1",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_v5e1"),
                                "--output-dir",
                                str(tmp / "out_v5e1"),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_v5e1, 0)
                    self.assertIn("RUNTIME_VARIANT = 'TPU'", ws.received_code)
                    self.assertTrue(any(m == "GET" and p == "/v1beta/runtimes/r-tpu" for m, p, _ in state.calls))
                    self.assertFalse(any(m == "POST" and p == "/v1beta/runtimes" for m, p, _ in state.calls))
                    self.assertEqual(state.deleted_runtimes, [])
                    self.assertIn("Keeping externally managed Colab runtime alive: runtimes/r-tpu", out_v5e1.getvalue())

                    #    c) Explicit --accelerator AUTO does NOT filter, so 2 runtimes still raise ambiguous error
                    err_auto_acc = io.StringIO()
                    with mock.patch.object(sys, "stderr", err_auto_acc), mock.patch.object(sys, "stdout", io.StringIO()):
                        rc_auto_acc = start_training.main(
                            [
                                "--config",
                                "vision_training/configs/gpu_100epochs.json",
                                "--stage",
                                "tile",
                                "--existing-runtime",
                                "auto",
                                "--accelerator",
                                "AUTO",
                                "--data-dir",
                                str(data_dir),
                                "--build-dir",
                                str(tmp / "build_auto_acc"),
                                "--output-dir",
                                str(tmp / "out_auto_acc"),
                                "--access-token",
                                "tok-ok",
                                "--api-base-url",
                                f"http://127.0.0.1:{srv.server_port}",
                            ]
                        )
                    self.assertEqual(rc_auto_acc, 1)
                    self.assertIn("runtimes/r-gpu", err_auto_acc.getvalue())
                    self.assertIn("runtimes/r-tpu", err_auto_acc.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()
            ws.close()


class TestJupyterControlPrimitives(unittest.TestCase):
    """Unit tests for ColabJupyterClient list_sessions/list_kernels/interrupt_kernel & execute_code options."""

    def setUp(self) -> None:
        self._env_patch = mock.patch.dict(
            os.environ,
            {"NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"},
            clear=False,
        )
        self._env_patch.start()
        self.ws = _LoopbackKernelWsServer("proxy-tok-1", stdout_text="Heartbeat line\n")
        self.state = _MockColabState(self.ws.port)
        self.srv = _make_mock_colab_server(self.state)
        self.srv_thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.srv_thread.start()
        self.base_url = f"http://127.0.0.1:{self.srv.server_port}"
        self.rest = start_training.ColabRestClient(access_token="tok-ok", base_url=self.base_url)

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.ws.close()
        self._env_patch.stop()

    def _make_jupyter(self) -> "start_training.ColabJupyterClient":
        runtime = {
            "name": "runtimes/rt-ctl",
            "connectionInfo": {
                "url": self.base_url,
                "token": "proxy-tok-1",
                "expireTime": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat().replace("+00:00", "Z"),
            },
        }
        return start_training.ColabJupyterClient(rest_client=self.rest, runtime=runtime, timeout=10.0)

    def _ws_url_patch(self, port: int):
        return mock.patch.object(
            start_training.ColabJupyterClient,
            "_ws_channels_url",
            lambda _self, k, s: f"ws://127.0.0.1:{port}/api/kernels/{k}/channels?session_id={s}",
        )

    def test_execution_cancelled_error_is_colab_api_error(self) -> None:
        self.assertTrue(issubclass(start_training.ExecutionCancelledError, start_training.ColabApiError))

    def test_list_sessions_and_list_kernels(self) -> None:
        jupyter = self._make_jupyter()
        sessions = [
            {
                "id": "sess-a",
                "name": "mahjong_cnn_training.ipynb",
                "path": "mahjong_cnn_training.ipynb",
                "kernel": {"id": "kern-a", "execution_state": "busy", "connections": 1},
            },
            {
                "id": "sess-b",
                "name": "_colab_rm_keepalive.ipynb",
                "path": "_colab_rm_keepalive.ipynb",
                "kernel": {"id": "kern-b", "execution_state": "idle", "connections": 0},
            },
        ]
        kernels = [
            {"id": "kern-a", "name": "python3", "execution_state": "busy"},
            {"id": "kern-b", "name": "python3", "execution_state": "idle"},
        ]
        self.state.sessions_payload = sessions
        self.state.kernels_payload = kernels
        self.assertEqual(jupyter.list_sessions(), sessions)
        self.assertEqual(jupyter.list_kernels(), kernels)
        # Requests carry the proxy token header against the documented Jupyter endpoints
        get_paths = [p for m, p, _ in self.state.calls if m == "GET"]
        self.assertIn("/api/sessions", get_paths)
        self.assertIn("/api/kernels", get_paths)
        for m, p, hdrs in self.state.calls:
            if p in ("/api/sessions", "/api/kernels"):
                self.assertEqual(hdrs.get("x-colab-runtime-proxy-token"), "proxy-tok-1")

        # Non-list JSON payloads normalize to []
        self.state.sessions_payload = {"unexpected": "dict"}
        self.state.kernels_payload = {"unexpected": "dict"}
        self.assertEqual(jupyter.list_sessions(), [])
        self.assertEqual(jupyter.list_kernels(), [])

        # Empty bodies normalize to []
        self.state.raw_get_overrides["/api/sessions"] = b""
        self.state.raw_get_overrides["/api/kernels"] = b""
        self.assertEqual(jupyter.list_sessions(), [])
        self.assertEqual(jupyter.list_kernels(), [])

    def test_interrupt_kernel_success_failure_and_empty(self) -> None:
        jupyter = self._make_jupyter()
        self.assertTrue(jupyter.interrupt_kernel("kern-a"))
        self.assertEqual(self.state.interrupted_kernels, ["kern-a"])
        post_calls = [(m, p) for m, p, _ in self.state.calls if m == "POST"]
        self.assertIn(("POST", "/api/kernels/kern-a/interrupt"), post_calls)

        # HTTP error -> False (best-effort, never raises)
        self.state.interrupt_failures["kern-gone"] = 404
        self.assertFalse(jupyter.interrupt_kernel("kern-gone"))
        self.assertEqual(self.state.interrupted_kernels, ["kern-a"])

        # Empty kernel id -> False without any network call
        self.state.calls.clear()
        self.assertFalse(jupyter.interrupt_kernel(""))
        self.assertEqual(self.state.calls, [])

        # Unreachable proxy -> False (network error swallowed)
        dead_rt = {
            "name": "",
            "connectionInfo": {"url": "http://127.0.0.1:9", "token": "proxy-tok-1"},
        }
        dead = start_training.ColabJupyterClient(rest_client=self.rest, runtime=dead_rt, timeout=2.0)
        self.assertFalse(dead.interrupt_kernel("kern-a"))

    def test_execute_code_default_writes_stdout_backward_compatible(self) -> None:
        jupyter = self._make_jupyter()
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with self._ws_url_patch(self.ws.port), mock.patch.object(sys, "stdout", out_buf), mock.patch.object(
            sys, "stderr", err_buf
        ):
            jupyter.execute_code("kern-1", "sess-1", "print('hi')", timeout=10.0)
        self.assertIn("Heartbeat line", out_buf.getvalue())
        self.assertEqual(self.ws.received_code, "print('hi')")

    def test_execute_code_output_callback_routes_stream_and_error(self) -> None:
        jupyter = self._make_jupyter()
        captured: list[tuple[str, str]] = []
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with self._ws_url_patch(self.ws.port), mock.patch.object(sys, "stdout", out_buf), mock.patch.object(
            sys, "stderr", err_buf
        ):
            jupyter.execute_code(
                "kern-1",
                "sess-1",
                "x = 1",
                timeout=10.0,
                output_callback=lambda name, text: captured.append((name, text)),
            )
        self.assertEqual(captured, [("stdout", "Heartbeat line\n")])
        self.assertEqual(out_buf.getvalue(), "")
        self.assertEqual(err_buf.getvalue(), "")

        # Error tracebacks are routed to output_callback("stderr", ...) and still raise ColabApiError
        self.ws.fail_execution = True
        captured.clear()
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with self._ws_url_patch(self.ws.port), mock.patch.object(sys, "stdout", out_buf), mock.patch.object(
            sys, "stderr", err_buf
        ):
            with self.assertRaises(start_training.ColabApiError) as ctx:
                jupyter.execute_code(
                    "kern-1",
                    "sess-1",
                    "raise RuntimeError('boom')",
                    timeout=10.0,
                    output_callback=lambda name, text: captured.append((name, text)),
                )
        self.assertNotIsInstance(ctx.exception, start_training.ExecutionCancelledError)
        self.assertIn("boom", str(ctx.exception))
        self.assertIn(("stdout", "Heartbeat line\n"), captured)
        stderr_items = [text for name, text in captured if name == "stderr"]
        self.assertTrue(any("Traceback: boom" in t for t in stderr_items), msg=str(captured))
        self.assertEqual(out_buf.getvalue(), "")
        self.assertEqual(err_buf.getvalue(), "")

    def test_execute_code_quiet_suppresses_stdout_and_stderr(self) -> None:
        jupyter = self._make_jupyter()
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with self._ws_url_patch(self.ws.port), mock.patch.object(sys, "stdout", out_buf), mock.patch.object(
            sys, "stderr", err_buf
        ):
            jupyter.execute_code("kern-1", "sess-1", "import time", timeout=10.0, quiet=True)
            self.ws.fail_execution = True
            with self.assertRaises(start_training.ColabApiError):
                jupyter.execute_code("kern-1", "sess-1", "raise SystemError", timeout=10.0, quiet=True)
        self.assertEqual(out_buf.getvalue(), "")
        self.assertEqual(err_buf.getvalue(), "")

    def test_execute_code_cancel_event_aborts_blocking_execution_promptly(self) -> None:
        jupyter = self._make_jupyter()
        blocking = _BlockingKernelWsServer("proxy-tok-1")
        try:
            # 1) cancel_event set while the remote cell is still running
            cancel_event = threading.Event()
            captured: list[tuple[str, str]] = []

            def _cancel_when_started() -> None:
                if blocking.execution_started.wait(timeout=5.0):
                    time.sleep(0.2)
                cancel_event.set()

            canceller = threading.Thread(target=_cancel_when_started, daemon=True)
            canceller.start()
            started = time.monotonic()
            with self._ws_url_patch(blocking.port):
                with self.assertRaises(start_training.ExecutionCancelledError) as ctx:
                    jupyter.execute_code(
                        "kern-train",
                        "sess-train",
                        "train()",
                        timeout=60.0,
                        cancel_event=cancel_event,
                        output_callback=lambda name, text: captured.append((name, text)),
                    )
            elapsed = time.monotonic() - started
            canceller.join(timeout=2.0)
            self.assertIsInstance(ctx.exception, start_training.ColabApiError)
            self.assertIn("cancel", str(ctx.exception).lower())
            self.assertLess(elapsed, 5.0, msg=f"cancel took {elapsed:.2f}s")
            self.assertIn(("stdout", "Epoch 1/5 started\n"), captured)
            self.assertEqual(blocking.received_codes, ["train()"])
            # The WebSocket is closed in finally -> server observes the disconnect promptly
            self.assertTrue(blocking.client_disconnected.wait(timeout=3.0))

            # 2) cancel_event already set before execution -> raises immediately
            pre_set = threading.Event()
            pre_set.set()
            started2 = time.monotonic()
            with self._ws_url_patch(blocking.port):
                with self.assertRaises(start_training.ExecutionCancelledError):
                    jupyter.execute_code(
                        "kern-train",
                        "sess-train",
                        "train_again()",
                        timeout=60.0,
                        cancel_event=pre_set,
                    )
            self.assertLess(time.monotonic() - started2, 3.0)

            # 3) Unset cancel_event behaves normally (fast loopback execution completes)
            with self._ws_url_patch(self.ws.port), mock.patch.object(sys, "stdout", io.StringIO()):
                jupyter.execute_code(
                    "kern-1", "sess-1", "ok()", timeout=10.0, cancel_event=threading.Event(), quiet=True
                )
            self.assertEqual(self.ws.received_code, "ok()")
        finally:
            blocking.close()


if __name__ == "__main__":
    unittest.main()
