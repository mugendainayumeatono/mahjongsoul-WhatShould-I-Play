#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline unit tests for vision_training/colab_runtime_manager.py."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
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
)


def _future_iso(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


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
                if rt_name in state.runtimes_by_name:
                    self._send_json(200, state.runtimes_by_name[rt_name])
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
                            "expireTime": _future_iso(2),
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
                self._send_json(
                    200,
                    {
                        "id": "sess-1",
                        "kernel": {"id": "kern-1"},
                        "req": json.loads(body.decode("utf-8")) if body else {},
                    },
                )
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
                state.deleted_sessions.append(parsed.path[len("/api/sessions/") :])
                self._send_json(204, {})
                return

            self._send_json(404, {"error": {"message": f"Unhandled DELETE {parsed.path}"}})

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


class TestColabRuntimeManagerCLI(unittest.TestCase):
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
        self.srv.shutdown()
        self.srv.server_close()
        self._env_patch.stop()

    def _run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.object(sys, "stdout", out_buf), mock.patch.object(sys, "stderr", err_buf):
            rc = crm.main(argv)
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def test_shared_auth_options_before_and_after_subcommand_and_token_file(self) -> None:
        # 1) Options AFTER subcommand
        rc, out, err = self._run_cli(
            [
                "specs",
                "--json",
                "--access-token",
                "tok-after",
                "--quota-project",
                "proj-after",
                "--api-base-url",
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
                "--access-token",
                "tok-before",
                "--quota-project",
                "proj-before",
                "--api-base-url",
                self.base_url,
                "list",
                "--json",
            ]
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertEqual(json.loads(out2), [])
        _, _, _, hdrs_before = self.state.calls[-1]
        self.assertEqual(hdrs_before.get("authorization"), "Bearer tok-before")
        self.assertEqual(hdrs_before.get("x-goog-user-project"), "proj-before")

        # 3) --token-file resolution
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
                        "--json",
                        "--token-file",
                        str(tok_file),
                        "--api-base-url",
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
                    "--foreground",
                    "--accelerator",
                    "T4",
                    "--high-mem",
                    "--runtime-id",
                    "my-t4-rt",
                    "--wait-timeout",
                    "180",
                    "--out-file",
                    str(out_file),
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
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

            # Verify --out-file content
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
                    "--foreground",
                    "--accelerator",
                    "V5E1",
                    "--json",
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
                    self.base_url,
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            parsed2 = json.loads(out2)
            self.assertEqual(parsed2["variant"], "TPU")
            self.assertEqual(parsed2["accelerator"], "V5E1")
            self.assertEqual(parsed2["shape"], "SHAPE_STANDARD")
            self.assertEqual(self.state.deleted_runtimes, [])

            # Verify --accelerator AUTO selects top eligible GPU (L4) and never deletes
            rc3, out3, err3 = self._run_cli(
                [
                    "acquire",
                    "--foreground",
                    "--accelerator",
                    "AUTO",
                    "--json",
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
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
                        "--foreground",
                        "--accelerator",
                        "V6E1",
                        "--wait-interval",
                        "12.5",
                        "--wait-retries",
                        "5",
                        "--wait-timeout",
                        "240",
                        "--out-file",
                        str(out_file),
                        "--json",
                        "--access-token",
                        "tok-ok",
                        "--api-base-url",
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
                    "--foreground",
                    "--accelerator",
                    "V6E1",
                    "--wait-retries",
                    "10",
                    "--json",
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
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
                    "--foreground",
                    "--accelerator",
                    "V6E1",
                    "--wait-interval",
                    "5",
                    "--wait-retries",
                    "2",
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
                    self.base_url,
                ]
            )
        self.assertEqual(rc2, 1)
        self.assertEqual(sleep_calls_retry, [5.0, 5.0])
        self.assertIn("context deadline exceeded", err2)
        self.assertEqual(self.state.deleted_runtimes, [])

    def test_acquire_invalid_wait_args_fail_before_network(self) -> None:
        bad_arg_cases = (
            ["--accelerator", "T4", "--wait-timeout", "0"],
            ["--accelerator", "T4", "--wait-timeout", "-10"],
            ["--accelerator", "T4", "--wait-timeout", "nan"],
            ["--accelerator", "T4", "--wait-timeout", "inf"],
            ["--accelerator", "T4", "--wait-interval", "-1"],
            ["--accelerator", "T4", "--wait-interval", "nan"],
            ["--accelerator", "T4", "--wait-interval", "inf"],
            ["--accelerator", "T4", "--wait-retries", "-1"],
            ["--accelerator", "   "],
            [],
        )
        for flags in bad_arg_cases:
            self.state.calls.clear()
            rc, out, err = self._run_cli(
                [
                    "acquire",
                    *flags,
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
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
            ["list", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc_empty_h, 0, msg=err)
        self.assertIn("No active Colab runtimes found", out_empty_h)

        rc_empty_j, out_empty_j, _ = self._run_cli(
            ["list", "--json", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc_empty_j, 0)
        self.assertEqual(json.loads(out_empty_j), [])

        rc_empty_n, out_empty_n, _ = self._run_cli(
            ["list", "--names-only", "--access-token", "tok-ok", "--api-base-url", self.base_url]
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
            ["list", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc_tbl, 0)
        self.assertIn("runtimes/rt-gpu-t4", out_tbl)
        self.assertIn("runtimes/rt-tpu-v5e1", out_tbl)
        self.assertIn("runtimes/rt-cpu", out_tbl)
        self.assertIn("--existing-runtime", out_tbl)
        self.assertIn("colab_runtime_manager.py release", out_tbl)

        # Filter by --accelerator (case-insensitive) + --json + --out-file
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "sub" / "tpu_list.json"
            rc_acc, out_acc, _ = self._run_cli(
                [
                    "list",
                    "--accelerator",
                    "v5e1",
                    "--json",
                    "--out-file",
                    str(out_file),
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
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

            # Also verify --out-file works in human table mode
            human_out_file = Path(tmpdir) / "all_human.json"
            rc_hum_out, out_hum_out, _ = self._run_cli(
                [
                    "list",
                    "--out-file",
                    str(human_out_file),
                    "--access-token",
                    "tok-ok",
                    "--api-base-url",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_hum_out, 0)
            self.assertIn("Saved 3 runtime record(s)", out_hum_out)
            self.assertEqual(len(json.loads(human_out_file.read_text(encoding="utf-8"))), 3)

        # Filter by --variant accepting VARIANT_GPU and lowercase cpu + --names-only
        rc_var1, out_var1, _ = self._run_cli(
            [
                "list",
                "--variant",
                "VARIANT_GPU",
                "--names-only",
                "--access-token",
                "tok-ok",
                "--api-base-url",
                self.base_url,
            ]
        )
        self.assertEqual(rc_var1, 0)
        self.assertEqual(out_var1.strip().splitlines(), ["runtimes/rt-gpu-t4"])

        rc_var2, out_var2, _ = self._run_cli(
            [
                "list",
                "--variant",
                "tpu",
                "--names-only",
                "--access-token",
                "tok-ok",
                "--api-base-url",
                self.base_url,
            ]
        )
        self.assertEqual(rc_var2, 0)
        self.assertEqual(out_var2.strip().splitlines(), ["runtimes/rt-tpu-v5e1"])

        # --json and --names-only are mutually exclusive
        with mock.patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                crm.parse_args(["list", "--json", "--names-only"])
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
            ["get", "runtimes/rt-gpu-1", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertIn("runtimes/rt-gpu-1", out1)
        self.assertIn("L4", out1)
        self.assertIn("GPU", out1)
        self.assertIn("--existing-runtime runtimes/rt-gpu-1", out1)

        # 2) Bare ID via `inspect` alias with `--json`
        rc2, out2, err2 = self._run_cli(
            ["get", "rt-tpu-2", "--json", "--access-token", "tok-ok", "--api-base-url", self.base_url]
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
                ["get", str(dict_file), "--json", "--access-token", "tok-ok", "--api-base-url", self.base_url]
            )
            self.assertEqual(rc3, 0, msg=err3)
            self.assertEqual(json.loads(out3)["name"], "runtimes/rt-gpu-1")

            rc4, out4, err4 = self._run_cli(
                ["get", str(one_list_file), "--json", "--access-token", "tok-ok", "--api-base-url", self.base_url]
            )
            self.assertEqual(rc4, 0, msg=err4)
            self.assertEqual(json.loads(out4)["name"], "runtimes/rt-tpu-2")

            self.state.calls.clear()
            rc5, _, err5 = self._run_cli(
                ["get", str(two_list_file), "--access-token", "tok-ok", "--api-base-url", self.base_url]
            )
            self.assertEqual(rc5, 1)
            self.assertIn("ERROR:", err5)
            self.assertEqual(self.state.calls, [])

            rc6, _, err6 = self._run_cli(
                ["get", str(tmp / "missing.json"), "--access-token", "tok-ok", "--api-base-url", self.base_url]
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
                        "--json",
                        "--access-token",
                        "tok-ok",
                        "--api-base-url",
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
            ["release", "runtimes/rt-solo", "--access-token", "tok-ok", "--api-base-url", self.base_url]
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

        # 1) --all with --accelerator filter
        rc1, out1, err1 = self._run_cli(
            [
                "release",
                "--all",
                "--accelerator",
                "v5e1",
                "--json",
                "--access-token",
                "tok-ok",
                "--api-base-url",
                self.base_url,
            ]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertEqual(json.loads(out1), {"released": ["runtimes/rt-v5e1"], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-v5e1"])

        # 2) --all with --variant filter
        self.state.deleted_runtimes.clear()
        rc2, out2, err2 = self._run_cli(
            [
                "release",
                "--all",
                "--variant",
                "VARIANT_GPU",
                "--json",
                "--access-token",
                "tok-ok",
                "--api-base-url",
                self.base_url,
            ]
        )
        self.assertEqual(rc2, 0, msg=err2)
        self.assertEqual(json.loads(out2), {"released": ["runtimes/rt-t4", "runtimes/rt-l4"], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, ["runtimes/rt-t4", "runtimes/rt-l4"])

        # 3) --all without filters releases everything
        self.state.deleted_runtimes.clear()
        rc3, out3, err3 = self._run_cli(
            ["release", "--all", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc3, 0, msg=err3)
        self.assertEqual(
            self.state.deleted_runtimes,
            ["runtimes/rt-t4", "runtimes/rt-l4", "runtimes/rt-v5e1"],
        )
        self.assertIn("3 released, 0 failed", out3)

        # 4) --all with 0 matches returns exit code 0 in both JSON and human modes
        self.state.deleted_runtimes.clear()
        rc4, out4, err4 = self._run_cli(
            [
                "release",
                "--all",
                "--accelerator",
                "H100",
                "--json",
                "--access-token",
                "tok-ok",
                "--api-base-url",
                self.base_url,
            ]
        )
        self.assertEqual(rc4, 0, msg=err4)
        self.assertEqual(json.loads(out4), {"released": [], "failed": []})
        self.assertEqual(self.state.deleted_runtimes, [])

        rc5, out5, err5 = self._run_cli(
            [
                "release",
                "--all",
                "--accelerator",
                "H100",
                "--access-token",
                "tok-ok",
                "--api-base-url",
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
                "--json",
                "--access-token",
                "tok-ok",
                "--api-base-url",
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
                "--access-token",
                "tok-ok",
                "--api-base-url",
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
                ["release"],  # missing targets and no --all
                ["release", "rt-1", "--all"],  # conflicting target + --all
                ["release", "rt-1", "--accelerator", "T4"],  # filter without --all
                ["release", "rt-1", "--variant", "GPU"],  # filter without --all
                ["release", "rt-1", "--wait-timeout", "0"],
                ["release", "rt-1", "--wait-timeout", "-5"],
                ["release", "rt-1", "--wait-timeout", "nan"],
                ["release", "rt-1", "--wait-timeout", "inf"],
                ["release", str(empty_json)],
            )
            for cmd in invalid_cases:
                self.state.calls.clear()
                rc, out, err = self._run_cli(
                    [*cmd, "--access-token", "tok-ok", "--api-base-url", self.base_url]
                )
                self.assertEqual(rc, 1, msg=f"Expected rc=1 for cmd={cmd}")
                self.assertEqual(out, "")
                self.assertIn("ERROR:", err)
                self.assertEqual(self.state.calls, [], msg=f"Should not call network for cmd={cmd}")

    def test_specs_human_and_json(self) -> None:
        rc1, out1, err1 = self._run_cli(
            ["specs", "--access-token", "tok-ok", "--api-base-url", self.base_url]
        )
        self.assertEqual(rc1, 0, msg=err1)
        self.assertIn("Available Google Colab Runtime Specs:", out1)
        self.assertIn("V5E1", out1)
        self.assertIn("V6E1", out1)
        self.assertIn("T4", out1)

        rc2, out2, err2 = self._run_cli(
            ["specs", "--json", "--access-token", "tok-ok", "--api-base-url", self.base_url]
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

                # 1) Acquire TPU runtime via colab_runtime_manager.main (--foreground --out-file + --json)
                rc_acq, out_acq, err_acq = self._run_cli(
                    [
                        "acquire",
                        "--foreground",
                        "--accelerator",
                        "V5E1",
                        "--out-file",
                        str(acquired_file),
                        "--json",
                        "--access-token",
                        oauth_token,
                        "--api-base-url",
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

                # 2) Query via colab_runtime_manager.main list --out-file and list --names-only
                rc_list, out_list, err_list = self._run_cli(
                    [
                        "list",
                        "--out-file",
                        str(listed_file),
                        "--json",
                        "--access-token",
                        oauth_token,
                        "--api-base-url",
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
                        "--names-only",
                        "--access-token",
                        oauth_token,
                        "--api-base-url",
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
                (data_dir / "1m").mkdir(parents=True)
                (data_dir / "1m" / "a.png").write_bytes(_build_minimal_png_bytes())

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
                        ws.received_code = ""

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
                                    "vision_training/configs/smoke.json",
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
                        self.assertEqual(self.state.deleted_sessions, ["sess-1"])
                        self.assertIn(expected_keep_line, stdout_text)
                        for text in (stdout_text, stderr_text):
                            self.assertNotIn(oauth_token, text)
                            self.assertNotIn(proxy_token, text)
                        if expected_rc == 0:
                            self.assertTrue((out_dir / "tile_cnn.onnx").is_file())

                # 5) Explicitly release via colab_runtime_manager.main using acquired --out-file
                rc_rel, out_rel, err_rel = self._run_cli(
                    [
                        "release",
                        str(acquired_file),
                        "--json",
                        "--access-token",
                        oauth_token,
                        "--api-base-url",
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
                        "--json",
                        "--access-token",
                        oauth_token,
                        "--api-base-url",
                        self.base_url,
                    ]
                )
                self.assertEqual(rc_after, 0, msg=err_after)
                self.assertEqual(json.loads(out_after), [])
        finally:
            ws.close()

    def _cleanup_state_daemons(self, state_dir: Path) -> None:
        """Ensure any background acquire daemon spawned in state_dir is terminated and reaped."""
        if not state_dir.exists():
            return
        for rec in crm._list_job_records(state_dir, running_only=True):
            pid = rec.get("pid")
            if isinstance(pid, int) and pid > 0:
                crm._terminate_pid(pid, stop_timeout=1.0)

    def test_acquire_daemon_default_writes_log_out_file_and_never_leaks_token(self) -> None:
        secret_token = "tok-daemon-secret-never-leak"
        self.state.sync_lifecycle_to_list = True
        self.state.create_runtime_responses = [
            (429, {"error": {"code": 429, "message": "CreateAssignment: generic::resource_exhausted"}}),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_dir = tmp / "rm_state"
            log_file = tmp / "custom_logs" / "v5e1_acquire.log"
            out_file = tmp / "acquired_daemon.json"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accelerator",
                    "V5E1",
                    "--wait-interval",
                    "0.05",
                    "--wait-retries",
                    "5",
                    "--state-dir",
                    str(state_dir),
                    "--log-file",
                    str(log_file),
                    "--out-file",
                    str(out_file),
                    "--json",
                    "--access-token",
                    secret_token,
                    "--api-base-url",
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
                        "--state-dir",
                        str(state_dir),
                        "--json",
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
                ["status", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_tbl, 0, msg=err_tbl)
            self.assertIn("succeeded (2/6)", out_tbl)
            rc_det, out_det, err_det = self._run_cli(
                ["status", job_id, "--state-dir", str(state_dir)]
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

            # Saved --out-file feeds directly into start_training.resolve_existing_runtime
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

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_dir = tmp / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            # 1) Launch first retrying background acquire (human launch output)
            rc1, out1, err1 = self._run_cli(
                [
                    "acquire",
                    "--accelerator",
                    "V5E1",
                    "--wait-interval",
                    "5",
                    "--wait-retries",
                    "50",
                    "--state-dir",
                    str(state_dir),
                    "--access-token",
                    "tok-stop-1",
                    "--api-base-url",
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
                    ["status", "--running-only", "--state-dir", str(state_dir), "--json"]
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

            rc_tbl_run, out_tbl_run, err_tbl_run = self._run_cli(
                ["status", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_tbl_run, 0, msg=err_tbl_run)
            self.assertIn(f"running ({job1_attempt}/51)", out_tbl_run)

            # 2) Stop single running job via `acquire --stop` without needing --job-id
            rc_stop1, out_stop1, err_stop1 = self._run_cli(
                [
                    "acquire",
                    "--stop",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_stop1, 0, msg=err_stop1)
            stop_payload1 = json.loads(out_stop1)
            self.assertEqual(len(stop_payload1["stopped"]), 1)
            self.assertEqual(stop_payload1["stopped"][0]["job_id"], job1_id)
            self.assertEqual(stop_payload1["failed"], [])
            self.assertFalse(crm._is_pid_alive(job1_pid))
            self.assertEqual(self.state.deleted_runtimes, [])

            rc_st1, out_st1, _ = self._run_cli(
                ["status", job1_id, "--state-dir", str(state_dir), "--json"]
            )
            self.assertEqual(rc_st1, 0)
            st1_rec = json.loads(out_st1)
            self.assertEqual(st1_rec["effective_status"], "stopped")
            stopped_attempt = st1_rec["current_attempt"]
            self.assertGreaterEqual(stopped_attempt, 1)
            self.assertEqual(st1_rec["total_attempts"], 51)
            self.assertEqual(st1_rec["status_display"], f"stopped ({stopped_attempt}/51)")
            self.assertIn("[STOPPED ", job1_log.read_text(encoding="utf-8"))

            rc_tbl_stop, out_tbl_stop, _ = self._run_cli(
                ["status", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_tbl_stop, 0)
            self.assertIn(f"stopped ({stopped_attempt}/51)", out_tbl_stop)

            # Stopping an already-stopped job explicitly via stop-acquire reports already_stopped & exits 0
            rc_again, out_again, err_again = self._run_cli(
                ["stop", job1_id, "--state-dir", str(state_dir), "--json"]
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
                    "--accelerator",
                    "V5E1",
                    "--wait-interval",
                    "5",
                    "--wait-retries",
                    "50",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                    "--access-token",
                    "tok-a",
                    "--api-base-url",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_a, 0, msg=err_a)
            job_a = json.loads(out_a)["job_id"]

            rc_b, out_b, err_b = self._run_cli(
                [
                    "acquire",
                    "--accelerator",
                    "L4",
                    "--wait-interval",
                    "5",
                    "--wait-retries",
                    "50",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                    "--access-token",
                    "tok-b",
                    "--api-base-url",
                    self.base_url,
                ]
            )
            self.assertEqual(rc_b, 0, msg=err_b)
            job_b = json.loads(out_b)["job_id"]

            # Ambiguous `acquire --stop` without --job-id or --all fails with exit 1 listing candidates
            rc_ambig, _, err_ambig = self._run_cli(
                ["acquire", "--stop", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_ambig, 1)
            self.assertIn(job_a, err_ambig)
            self.assertIn(job_b, err_ambig)

            # Filtered `acquire --stop --accelerator L4` stops only job_b
            rc_filt, out_filt, err_filt = self._run_cli(
                ["acquire", "--stop", "--accelerator", "L4", "--state-dir", str(state_dir), "--json"]
            )
            self.assertEqual(rc_filt, 0, msg=err_filt)
            filt_payload = json.loads(out_filt)
            self.assertEqual([x["job_id"] for x in filt_payload["stopped"]], [job_b])

            # `stop-acquire --all` stops the remaining job_a (human output)
            rc_all, out_all, err_all = self._run_cli(
                ["stop", "--all", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_all, 0, msg=err_all)
            self.assertIn(job_a, out_all)

            # Stopping when 0 jobs running returns exit 0 cleanly
            rc_none, out_none, _ = self._run_cli(["stop", "--state-dir", str(state_dir)])
            self.assertEqual(rc_none, 0)
            self.assertIn("No running acquire daemon jobs found", out_none)

    def test_acquire_daemon_failure_records_error_in_log_and_state(self) -> None:
        self.state.sticky_create_runtime_response = (
            403,
            {"error": {"code": 403, "message": "Permission denied for resource"}},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accelerator",
                    "V6E1",
                    "--wait-retries",
                    "5",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                    "--access-token",
                    "tok-403",
                    "--api-base-url",
                    self.base_url,
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            job_id = json.loads(out)["job_id"]

            deadline = time.monotonic() + 10.0
            rec = None
            while time.monotonic() < deadline:
                rc_st, out_st, _ = self._run_cli(
                    ["status", job_id, "--state-dir", str(state_dir), "--json"]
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
                ["status", "--state-dir", str(state_dir)]
            )
            self.assertEqual(rc_tbl_fail, 0)
            self.assertIn("failed (1/6)", out_tbl_fail)

    def test_acquire_stop_and_daemon_flag_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            bad_cases = (
                ["acquire", "--stop", "--foreground", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--out-file", str(Path(tmpdir) / "x.json"), "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--high-mem", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--runtime-id", "abc", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--log-file", str(Path(tmpdir) / "x.log"), "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--all", "--job-id", "j1", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--job-id", "j1", "--accelerator", "T4", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--stop-timeout", "0", "--state-dir", str(state_dir)],
                ["acquire", "--stop", "--job-id", "does-not-exist", "--state-dir", str(state_dir)],
                ["acquire", "--accelerator", "T4", "--all", "--state-dir", str(state_dir)],
                ["acquire", "--accelerator", "T4", "--job-id", "j1", "--state-dir", str(state_dir)],
                ["stop", "--all", "j1", "--state-dir", str(state_dir)],
                ["stop", "j1", "--accelerator", "T4", "--state-dir", str(state_dir)],
                ["stop", "--stop-timeout", "-1", "--state-dir", str(state_dir)],
                ["status", "missing-job", "--state-dir", str(state_dir)],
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
                    "--foreground",
                    "--accelerator",
                    "T4",
                    "--log-file",
                    str(fg_log),
                    "--json",
                    "--access-token",
                    "tok-fg",
                    "--api-base-url",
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

            rc_empty, out_empty, _ = self._run_cli(["status", "--state-dir", str(state_dir)])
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
            {"acquire", "stop", "status", "list", "get", "release", "specs"},
        )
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
        )
        for alias in removed_aliases:
            with mock.patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    crm.parse_args([alias])
            self.assertNotEqual(ctx.exception.code, 0, msg=f"Removed alias {alias!r} should fail")

    def test_acquire_default_wait_interval_and_100_total_attempts(self) -> None:
        parsed = crm.parse_args(["acquire", "--accelerator", "V5E1"])
        self.assertEqual(parsed.wait_interval, 3.0)
        self.assertEqual(parsed.wait_retries, 99)

        with tempfile.TemporaryDirectory() as tmpdir:
            state_dir = Path(tmpdir) / "rm_state"
            self.addCleanup(self._cleanup_state_daemons, state_dir)

            rc, out, err = self._run_cli(
                [
                    "acquire",
                    "--accelerator",
                    "V5E1",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                    "--access-token",
                    "tok-defaults",
                    "--api-base-url",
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
                    ["status", job_id, "--state-dir", str(state_dir), "--json"]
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


if __name__ == "__main__":
    unittest.main()
