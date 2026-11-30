"""Build a clean, secret-free zip bundle for updating the private Kaggle Dataset.

Packages:
  1. All git-tracked repository source files (zero secrets, zero raw PDFs, zero checkpoints)
  2. COMMIT_SHA.txt containing the verified HEAD git commit hash
  3. The 3 required private training files:
     - data/annotations/labels.csv
     - data/splits/splits.json
     - data/processed/train_unlabeled_dapt.parquet

Usage:
    python scripts/build_kaggle_bundle.py
    python scripts/build_kaggle_bundle.py --out dist/climatescope_kaggle_upload.zip
"""

from __future__ import annotations

import argparse
import subprocess
import zipfile
from pathlib import Path

REQUIRED_PRIVATE_FILES = (
    Path("data/annotations/labels.csv"),
    Path("data/splits/splits.json"),
    Path("data/processed/train_unlabeled_dapt.parquet"),
)

EXCLUDED_TOP_LEVEL = {
    "notebook588d3f6581 (1).ipynb",
}


def get_tracked_files(repo_root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files"],
        check=True,
        capture_output=True,
        text=True,
    )
    paths: list[Path] = []
    for line in result.stdout.splitlines():
        rel = Path(line.strip())
        if not line.strip() or rel.name in EXCLUDED_TOP_LEVEL:
            continue
        if (repo_root / rel).is_file():
            paths.append(rel)
    return paths


def get_head_commit(repo_root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def has_uncommitted_changes(repo_root: Path) -> bool:
    result = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def build_bundle(
    repo_root: Path,
    output_zip: Path,
    allow_dirty: bool = False,
) -> dict[str, object]:
    if has_uncommitted_changes(repo_root) and not allow_dirty:
        raise RuntimeError(
            "Repository has uncommitted tracked changes. Commit first so COMMIT_SHA.txt "
            "matches the bundled code (or pass --allow-dirty for a local dry run)."
        )

    missing_private = [
        str(rel) for rel in REQUIRED_PRIVATE_FILES if not (repo_root / rel).is_file()
    ]
    if missing_private:
        raise FileNotFoundError(
            f"Missing required private training files: {missing_private}"
        )

    commit_sha = get_head_commit(repo_root)
    tracked_files = get_tracked_files(repo_root)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()

    written: set[str] = set()
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for rel in tracked_files:
            arcname = rel.as_posix()
            # Never bundle accidental secrets or raw PDFs even if misconfigured.
            if arcname.startswith(".env") or arcname.startswith("data/raw/"):
                continue
            data = (repo_root / rel).read_bytes()
            # Normalize shell scripts to LF for Linux/Kaggle execution.
            if rel.suffix == ".sh":
                data = data.replace(b"\r\n", b"\n")
            bundle.writestr(arcname, data)
            written.add(arcname)

        for rel in REQUIRED_PRIVATE_FILES:
            arcname = rel.as_posix()
            if arcname not in written:
                bundle.write(repo_root / rel, arcname)
                written.add(arcname)

        bundle.writestr("COMMIT_SHA.txt", f"{commit_sha}\n")
        written.add("COMMIT_SHA.txt")

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    return {
        "output_zip": str(output_zip),
        "commit_sha": commit_sha,
        "n_files": len(written),
        "size_mb": round(size_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="dist/climatescope_kaggle_upload.zip",
        help="Destination path for the Kaggle private dataset upload zip.",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow bundling even if tracked files have uncommitted edits.",
    )
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    info = build_bundle(
        repo_root=repo_root,
        output_zip=(repo_root / args.out).resolve(),
        allow_dirty=args.allow_dirty,
    )
    print(
        f"Created Kaggle bundle: {info['output_zip']} "
        f"({info['n_files']} files, {info['size_mb']} MB, commit={info['commit_sha'][:12]})"
    )


if __name__ == "__main__":
    main()
