#!/usr/bin/env python3
"""One-click packager and training launcher for Mahjong Soul from-scratch CNNs."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import string
import subprocess
import sys
import webbrowser
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
COLAB_URL = "https://colab.research.google.com/?authuser=1"
DRIVE_SUBPATH = Path("AI") / "mahjongsoul-WhatShould-I-Play"


def get_repo_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def resolve_input_dir(raw_path: str, repo_root: Path) -> Path:
    """Resolve an input directory relative to CWD first, then repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    return (repo_root / candidate).resolve()


def resolve_output_dir(raw_path: str, repo_root: Path) -> Path:
    """Resolve an output directory, anchoring the default path under repo root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    if raw_path.replace("\\", "/").rstrip("/") == "vision_training/build":
        return (repo_root / "vision_training" / "build").resolve()
    return (Path.cwd() / candidate).resolve()


def collect_dataset_images(data_dir: Path) -> List[Tuple[Path, str]]:
    """Collect dataset image files and their zip archive paths under vision_training/data_set/."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    collected: List[Tuple[Path, str]] = []
    for class_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for img_path in sorted(class_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                rel = img_path.relative_to(data_dir).as_posix()
                collected.append((img_path, f"vision_training/data_set/{rel}"))
    return collected


def build_training_bundle(
    repo_root: Path,
    data_dir: Path,
    build_dir: Path,
) -> Tuple[Path, int, int]:
    """Package code, dataset images, and sample screenshot into mahjong_cnn_bundle.zip."""
    build_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = build_dir / "mahjong_cnn_bundle.zip"

    vision_dir = repo_root / "vision_training"
    cnn_dir = vision_dir / "cnn"
    if not cnn_dir.is_dir():
        raise FileNotFoundError(f"Missing CNN package directory: {cnn_dir}")

    code_files: List[Tuple[Path, str]] = []
    for py_file in sorted(cnn_dir.glob("*.py")):
        code_files.append((py_file, f"vision_training/cnn/{py_file.name}"))

    for rel_name in ("train_cnn.py", "infer_screenshot.py", "test_cnn_pipeline.py"):
        src_path = vision_dir / rel_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing required training pipeline file: {src_path}")
        code_files.append((src_path, f"vision_training/{rel_name}"))

    dataset_images = collect_dataset_images(data_dir)
    sample_src = repo_root / "test_data" / "测试图_12.png"

    total_files = 0
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for src_path, arcname in code_files:
            zf.write(src_path, arcname=arcname)
            total_files += 1

        for img_path, arcname in dataset_images:
            zf.write(img_path, arcname=arcname)
            total_files += 1

        if sample_src.is_file():
            zf.write(sample_src, arcname="sample_screenshots/sample_game.png")
            total_files += 1

    return bundle_path, total_files, len(dataset_images)


def patch_colab_notebook(
    template_path: Path,
    dest_path: Path,
    mode: str,
    stage: str,
) -> Path:
    """Write a copy of colab_train_cnn.ipynb with RUN_MODE and STAGE patched."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Notebook template not found: {template_path}")

    nb = json.loads(template_path.read_text(encoding="utf-8"))
    run_mode_re = re.compile(r'^(RUN_MODE\s*=\s*)"[^"]*"(.*)$')
    stage_re = re.compile(r'^(STAGE\s*=\s*)"[^"]*"(.*)$')

    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        lines = source.splitlines(keepends=True) if isinstance(source, str) else list(source)
        patched_lines = []
        for line in lines:
            line = run_mode_re.sub(rf'\1"{mode}"\2', line)
            line = stage_re.sub(rf'\1"{stage}"\2', line)
            patched_lines.append(line)
        cell["source"] = patched_lines

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return dest_path


def find_google_drive_project_dir(extra_roots: Optional[Iterable[Path]] = None) -> Optional[Path]:
    """Find an existing local Google Drive sync directory for the project."""
    home = Path.home()
    direct_candidates: List[Path] = [
        Path(r"G:\My Drive") / DRIVE_SUBPATH,
        Path(r"G:\我的云端硬盘") / DRIVE_SUBPATH,
        home / "Google Drive" / "My Drive" / DRIVE_SUBPATH,
        home / "My Drive" / DRIVE_SUBPATH,
    ]
    if extra_roots:
        direct_candidates.extend(extra_roots)

    for candidate in direct_candidates:
        if candidate.is_dir():
            return candidate

    drive_roots: List[Path] = [
        home / "Google Drive" / "My Drive",
        home / "My Drive",
    ]
    for letter in string.ascii_uppercase:
        if letter in ("A", "B", "C"):
            continue
        drive_roots.append(Path(f"{letter}:\\My Drive"))
        drive_roots.append(Path(f"{letter}:\\我的云端硬盘"))

    for root in drive_roots:
        if root.is_dir():
            target = root / DRIVE_SUBPATH
            target.mkdir(parents=True, exist_ok=True)
            return target

    return None


def print_colab_instructions(
    bundle_path: Path,
    notebook_path: Path,
    drive_dir: Optional[Path],
    mode: str,
    stage: str,
) -> None:
    """Print concise Colab upload and execution steps."""
    print("\n=== Google Colab Training Ready ===")
    print(f"Bundle   : {bundle_path}")
    print(f"Notebook : {notebook_path} (RUN_MODE={mode!r}, STAGE={stage!r})")
    if drive_dir is not None:
        print(f"Drive    : Synced to {drive_dir}")
        print("Next steps:")
        print("  1. In Colab, open colab_train_cnn.ipynb (from Google Drive or upload it).")
        print("  2. Set Runtime -> Change runtime type -> GPU (T4 / L4 / A100).")
        print("  3. Run cells 2 -> 6 (Cell 3 mounts Drive and loads mahjong_cnn_bundle.zip automatically).")
        print("  4. After training, download mahjong_cnn_outputs.zip (or copy from Drive) into vision_training/outputs/.")
    else:
        print("Drive    : Local Google Drive sync folder not detected.")
        print("Next steps:")
        print(f"  1. In Colab, upload and open: {notebook_path}")
        print("  2. Set Runtime -> Change runtime type -> GPU (T4 / L4 / A100).")
        print(f"  3. Upload {bundle_path.name} to /content/ in the Colab Files pane (or let Cell 3 prompt you).")
        print("  4. Run cells 2 -> 6 and download mahjong_cnn_outputs.zip into vision_training/outputs/.")


def run_local_training(
    repo_root: Path,
    data_dir: Path,
    mode: str,
    stage: str,
) -> int:
    """Verify local PyTorch availability and execute train_cnn.py."""
    if importlib.util.find_spec("torch") is None:
        print(
            "ERROR: PyTorch ('torch') is not installed in the current Python environment.\n"
            "Local CNN training requires PyTorch (with CUDA recommended).\n"
            "Options:\n"
            "  - Use Colab GPU training (recommended): python vision_training/start_training.py --target colab\n"
            "  - Or install PyTorch locally in this environment and re-run with --target local.",
            file=sys.stderr,
        )
        return 1

    output_dir = repo_root / "vision_training" / "outputs"
    cmd = [
        sys.executable,
        str(repo_root / "vision_training" / "train_cnn.py"),
        "--stage",
        stage,
        "--mode",
        mode,
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
    ]
    sample_path = repo_root / "test_data" / "测试图_12.png"
    if sample_path.is_file():
        cmd.extend(["--sample-screenshot", str(sample_path)])

    print("Running local training:", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=str(repo_root), check=False)
    return int(completed.returncode)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the training packager and launcher."""
    parser = argparse.ArgumentParser(
        description="Package Mahjong Soul CNN training bundle and launch Colab or local training."
    )
    parser.add_argument(
        "--target",
        choices=("colab", "local"),
        default="colab",
        help="Training target: 'colab' (default) or 'local'.",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "smoke"),
        default="full",
        help="Training mode: 'full' (default) or 'smoke'.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "tile", "detector"),
        default="all",
        help="Training stage: 'all' (default), 'tile', or 'detector'.",
    )
    parser.add_argument(
        "--data-dir",
        default="vision_training/data_set",
        help="Path to tile dataset directory (default: vision_training/data_set).",
    )
    parser.add_argument(
        "--build-dir",
        default="vision_training/build",
        help="Output build directory for bundle and notebook (default: vision_training/build).",
    )
    parser.add_argument(
        "--package-only",
        action="store_true",
        help="Only build mahjong_cnn_bundle.zip and patched colab_train_cnn.ipynb without launching.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open Google Colab in the web browser when --target colab is used.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for packaging and launching Mahjong Soul CNN training."""
    args = parse_args(argv)
    repo_root = get_repo_root()
    data_dir = resolve_input_dir(args.data_dir, repo_root)
    build_dir = resolve_output_dir(args.build_dir, repo_root)

    bundle_path, total_files, image_count = build_training_bundle(
        repo_root=repo_root,
        data_dir=data_dir,
        build_dir=build_dir,
    )
    notebook_path = patch_colab_notebook(
        template_path=repo_root / "vision_training" / "colab_train_cnn.ipynb",
        dest_path=build_dir / "colab_train_cnn.ipynb",
        mode=args.mode,
        stage=args.stage,
    )

    size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(
        f"Packaged {total_files} files ({image_count} dataset images) -> "
        f"{bundle_path} ({size_mb:.2f} MB)"
    )
    print(f"Configured notebook -> {notebook_path}")

    if args.package_only:
        return 0

    if args.target == "colab":
        drive_dir = find_google_drive_project_dir()
        if drive_dir is not None:
            shutil.copy2(bundle_path, drive_dir / bundle_path.name)
            shutil.copy2(notebook_path, drive_dir / notebook_path.name)

        if not args.no_browser:
            webbrowser.open(COLAB_URL)

        print_colab_instructions(
            bundle_path=bundle_path,
            notebook_path=notebook_path,
            drive_dir=drive_dir,
            mode=args.mode,
            stage=args.stage,
        )
        return 0

    return run_local_training(
        repo_root=repo_root,
        data_dir=data_dir,
        mode=args.mode,
        stage=args.stage,
    )


if __name__ == "__main__":
    raise SystemExit(main())
