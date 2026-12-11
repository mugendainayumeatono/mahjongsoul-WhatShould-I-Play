#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雀魂麻将识别与何切建议 CLI 集成测试脚本

遍历 test_data 目录下的全部测试图片，逐张以 `--image` 命令行方式调用
mahjongsoul_advisor.py 进行端到端识别，并将原始截图（*_<ts>_raw.png）、
调试标注图（*_<ts>_debug.png）、检测框坐标数据（*_<ts>_boxes.txt）与
单张识别报告（*_result.txt）输出到 debug_output 目录。

用法：
    python test/run_integration_tests.py
    python test/run_integration_tests.py --cn
    python test/run_integration_tests.py --test-dir test_data --debug-dir debug_output
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


REPO_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TEST_DIR = (
    REPO_DIR / "test_data"
    if (REPO_DIR / "test_data").is_dir()
    else REPO_DIR / "golden_master"
)
DEFAULT_DEBUG_DIR = REPO_DIR / "debug_output"
RECOGNIZE_SCRIPT = REPO_DIR / "mahjongsoul_advisor.py"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class ImageIntegrationOutcome:
    """单张图片 `--image` CLI 集成测试执行结果"""
    image_path: Path
    debug_image_path: Path
    result_text_path: Path
    returncode: int
    wall_seconds: float
    passed: bool
    stdout: str
    stderr: str
    error_reason: str = ""
    raw_image_path: Optional[Path] = None
    boxes_text_path: Optional[Path] = None


def collect_test_images(test_dir: Path) -> List[Path]:
    """收集测试目录中的全部待测图片（按文件名排序）"""
    if not test_dir.exists() or not test_dir.is_dir():
        return []
    return sorted(
        p for p in test_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _extract_saved_path(stdout: str, label: str) -> Optional[Path]:
    """从 CLI 标准输出中提取指定保存标签（如“原始截图已保存至”）对应的最后一条文件路径。"""
    prefix = f"{label}:"
    found: Optional[Path] = None
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith(prefix):
            path_text = stripped[len(prefix):].strip()
            if path_text:
                found = Path(path_text)
    return found


def _is_valid_new_saved_image(
    candidate: Optional[Path],
    *,
    debug_dir_norm: str,
    preexisting_files: set[str],
    expected_prefix: str,
    expected_suffix: str,
) -> bool:
    """校验保存图像路径为本次新生成、位于 debug_dir 内、非空且符合命名规范。"""
    if candidate is None:
        return False
    try:
        resolved = candidate.resolve()
    except OSError:
        return False
    resolved_norm = os.path.normcase(str(resolved))
    if os.path.normcase(str(resolved.parent)) != debug_dir_norm:
        return False
    if resolved_norm in preexisting_files:
        return False
    if not candidate.exists() or not candidate.is_file():
        return False
    try:
        if candidate.stat().st_size <= 0:
            return False
    except OSError:
        return False
    name = candidate.name
    return name.startswith(expected_prefix) and name.endswith(expected_suffix)


def run_single_image_cli(
    img_path: Path,
    debug_dir: Path,
    show_cn: bool = False,
    script_path: Path = RECOGNIZE_SCRIPT,
) -> ImageIntegrationOutcome:
    """以 `--image` 方式调用 mahjongsoul_advisor.py 对单张图片执行端到端识别并保存输出"""
    cmd: List[str] = [
        sys.executable,
        str(script_path),
        "--image",
        str(img_path),
        "--save",
        "--debug-dir",
        str(debug_dir),
    ]
    if show_cn:
        cmd.append("--cn")

    debug_dir.mkdir(parents=True, exist_ok=True)
    result_txt = debug_dir / f"{img_path.stem}_result.txt"
    # 运行前清理旧文本报告，并记录既有文件集合，既保留历史防重名截图又防止伪造输出误判 PASS
    result_txt.unlink(missing_ok=True)
    debug_dir_norm = os.path.normcase(str(debug_dir.resolve()))
    preexisting_files = {
        os.path.normcase(str(p.resolve()))
        for p in debug_dir.iterdir()
        if p.is_file()
    }

    child_env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=child_env,
        check=False,
    )
    wall_sec = time.perf_counter() - t0

    raw_img = _extract_saved_path(proc.stdout, "原始截图已保存至")
    debug_img = _extract_saved_path(proc.stdout, "调试标注图已保存至")
    boxes_txt = _extract_saved_path(proc.stdout, "检测框数据已保存至")
    expected_prefix = f"{img_path.stem}_"
    raw_valid = _is_valid_new_saved_image(
        raw_img,
        debug_dir_norm=debug_dir_norm,
        preexisting_files=preexisting_files,
        expected_prefix=expected_prefix,
        expected_suffix="_raw.png",
    )
    debug_valid = _is_valid_new_saved_image(
        debug_img,
        debug_dir_norm=debug_dir_norm,
        preexisting_files=preexisting_files,
        expected_prefix=expected_prefix,
        expected_suffix="_debug.png",
    )
    boxes_valid = _is_valid_new_saved_image(
        boxes_txt,
        debug_dir_norm=debug_dir_norm,
        preexisting_files=preexisting_files,
        expected_prefix=expected_prefix,
        expected_suffix="_boxes.txt",
    )

    reasons: List[str] = []
    if proc.returncode != 0:
        reasons.append(f"exit_code={proc.returncode}")
    if not raw_valid:
        reasons.append(f"missing_raw_image={img_path.stem}")
    if not debug_valid:
        reasons.append(f"missing_debug_image={img_path.stem}")
    if not boxes_valid:
        reasons.append(f"missing_boxes_txt={img_path.stem}")
    valid_stems: List[Tuple[str, str]] = []
    if raw_valid:
        assert raw_img is not None
        valid_stems.append((raw_img.name, raw_img.name[:-len("_raw.png")]))
    if debug_valid:
        assert debug_img is not None
        valid_stems.append((debug_img.name, debug_img.name[:-len("_debug.png")]))
    if boxes_valid:
        assert boxes_txt is not None
        valid_stems.append((boxes_txt.name, boxes_txt.name[:-len("_boxes.txt")]))
    if len({stem for _, stem in valid_stems}) > 1:
        reasons.append("mismatched_save_pair=" + "!=".join(name for name, _ in valid_stems))
    if "画面来源:" not in proc.stdout:
        reasons.append("missing_report_header")
    if "未在画面中检测到雀魂麻将对局窗口" in proc.stdout:
        reasons.append("mahjong_window_not_detected")

    text_sections = [proc.stdout.rstrip()]
    if proc.stderr.strip():
        text_sections.append(f"[stderr]\n{proc.stderr.rstrip()}")
    result_txt.write_text("\n\n".join(s for s in text_sections if s) + "\n", encoding="utf-8")

    return ImageIntegrationOutcome(
        image_path=img_path,
        debug_image_path=debug_img if debug_valid and debug_img is not None else (debug_dir / f"{img_path.stem}_debug.png"),
        result_text_path=result_txt,
        returncode=proc.returncode,
        wall_seconds=wall_sec,
        passed=(len(reasons) == 0),
        stdout=proc.stdout,
        stderr=proc.stderr,
        error_reason="; ".join(reasons),
        raw_image_path=raw_img if raw_valid else None,
        boxes_text_path=boxes_txt if boxes_valid else None,
    )


def run_integration_tests(
    test_dir: Path = DEFAULT_TEST_DIR,
    debug_dir: Path = DEFAULT_DEBUG_DIR,
    show_cn: bool = False,
    script_path: Path = RECOGNIZE_SCRIPT,
) -> int:
    """对 test_dir 中所有图片运行 `--image` CLI 集成测试并输出到 debug_dir"""
    images = collect_test_images(test_dir)
    if not images:
        print(f"错误：在测试目录 {test_dir} 中未找到任何待测图片", file=sys.stderr, flush=True)
        return 1

    debug_dir.mkdir(parents=True, exist_ok=True)
    outcomes: List[ImageIntegrationOutcome] = []

    total = len(images)
    for idx, img_path in enumerate(images, 1):
        outcome = run_single_image_cli(
            img_path=img_path,
            debug_dir=debug_dir,
            show_cn=show_cn,
            script_path=script_path,
        )
        outcomes.append(outcome)
        status = "PASS" if outcome.passed else f"FAIL ({outcome.error_reason})"
        header = f"=== [{idx}/{total}] {img_path.name} | {status} | CLI耗时 {outcome.wall_seconds:.2f}s ==="
        print(header, flush=True)
        if outcome.stdout.strip():
            print(outcome.stdout.rstrip(), flush=True)
        if outcome.stderr.strip():
            print(f"[stderr] {outcome.stderr.rstrip()}", file=sys.stderr, flush=True)
        print(f"结果文本已保存至: {outcome.result_text_path}", flush=True)
        print(flush=True)

    passed_count = sum(1 for o in outcomes if o.passed)
    summary_line = (
        f"集成测试完成: {passed_count}/{total} 通过（仅代表 CLI 执行与结果生成成功，请人工核对标注图与文本），"
        f"输出目录: {debug_dir.resolve()}"
    )
    print(summary_line, flush=True)
    return 0 if passed_count == total else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    parser = argparse.ArgumentParser(
        description="按 --image 方式对 test_data 下全部图片执行集成测试，并输出结果到 debug_output",
    )
    parser.add_argument("--test-dir", default=str(DEFAULT_TEST_DIR), help="待测图片目录（默认：test_data）")
    parser.add_argument("--debug-dir", default=str(DEFAULT_DEBUG_DIR), help="检测结果输出目录（默认：debug_output）")
    parser.add_argument("--cn", "--chinese", dest="show_cn", action="store_true", help="输出附带中文牌面")
    args = parser.parse_args(argv)

    return run_integration_tests(
        test_dir=Path(args.test_dir),
        debug_dir=Path(args.debug_dir),
        show_cn=args.show_cn,
    )


if __name__ == "__main__":
    sys.exit(main())
