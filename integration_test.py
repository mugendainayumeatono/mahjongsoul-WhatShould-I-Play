#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
雀魂麻将识别 CLI 集成测试脚本

遍历 test_data 目录下的全部测试图片，逐张以 `--image` 命令行方式调用
recognize_mahjong.py 进行端到端识别，并将调试标注图（*_debug.png）、
单张识别报告（*_result.txt）与汇总报告（integration_report.txt）
统一输出到 debug_output 目录。

用法：
    python integration_test.py
    python integration_test.py --cn
    python integration_test.py --test-dir test_data --debug-dir debug_output
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence


REPO_DIR = Path(__file__).resolve().parent
DEFAULT_TEST_DIR = REPO_DIR / "test_data"
DEFAULT_DEBUG_DIR = REPO_DIR / "debug_output"
RECOGNIZE_SCRIPT = REPO_DIR / "recognize_mahjong.py"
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


def collect_test_images(test_dir: Path) -> List[Path]:
    """收集测试目录中的全部待测图片（按文件名排序，跳过 *_debug 输出图）"""
    if not test_dir.exists() or not test_dir.is_dir():
        return []
    return sorted(
        p for p in test_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and not p.stem.endswith("_debug")
    )


def run_single_image_cli(
    img_path: Path,
    debug_dir: Path,
    show_cn: bool = False,
    script_path: Path = RECOGNIZE_SCRIPT,
) -> ImageIntegrationOutcome:
    """以 `--image` 方式调用 recognize_mahjong.py 对单张图片执行端到端识别并保存输出"""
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

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    wall_sec = time.perf_counter() - t0

    debug_img = debug_dir / f"{img_path.stem}_debug.png"
    result_txt = debug_dir / f"{img_path.stem}_result.txt"

    reasons: List[str] = []
    if proc.returncode != 0:
        reasons.append(f"exit_code={proc.returncode}")
    if not debug_img.exists() or debug_img.stat().st_size == 0:
        reasons.append(f"missing_debug_image={debug_img.name}")
    if "画面来源:" not in proc.stdout:
        reasons.append("missing_report_header")

    text_sections = [proc.stdout.rstrip()]
    if proc.stderr.strip():
        text_sections.append(f"[stderr]\n{proc.stderr.rstrip()}")
    result_txt.write_text("\n\n".join(s for s in text_sections if s) + "\n", encoding="utf-8")

    return ImageIntegrationOutcome(
        image_path=img_path,
        debug_image_path=debug_img,
        result_text_path=result_txt,
        returncode=proc.returncode,
        wall_seconds=wall_sec,
        passed=(len(reasons) == 0),
        stdout=proc.stdout,
        stderr=proc.stderr,
        error_reason="; ".join(reasons),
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
        print(f"错误：在测试目录 {test_dir} 中未找到任何待测图片", file=sys.stderr)
        return 1

    debug_dir.mkdir(parents=True, exist_ok=True)
    outcomes: List[ImageIntegrationOutcome] = []
    report_lines: List[str] = [
        f"集成测试目录: {test_dir}",
        f"输出目录: {debug_dir}",
        f"待测图片数: {len(images)}",
        "",
    ]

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
        print(header)
        if outcome.stdout.strip():
            print(outcome.stdout.rstrip())
        if outcome.stderr.strip():
            print(f"[stderr] {outcome.stderr.rstrip()}", file=sys.stderr)
        print(f"结果文本已保存至: {outcome.result_text_path}")
        print()

        report_lines.append(header)
        if outcome.stdout.strip():
            report_lines.append(outcome.stdout.rstrip())
        if outcome.stderr.strip():
            report_lines.append(f"[stderr]\n{outcome.stderr.rstrip()}")
        report_lines.append(f"调试标注图: {outcome.debug_image_path.name}")
        report_lines.append(f"文本结果: {outcome.result_text_path.name}")
        report_lines.append("")

    passed_count = sum(1 for o in outcomes if o.passed)
    summary_line = f"集成测试完成: {passed_count}/{total} 通过，输出目录: {debug_dir.resolve()}"
    report_lines.append(summary_line)

    summary_path = debug_dir / "integration_report.txt"
    summary_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(summary_line)
    print(f"汇总报告已保存至: {summary_path.resolve()}")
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
