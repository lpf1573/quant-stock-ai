"""
Create a local git snapshot for the daily stockenv update.

This script intentionally commits only project code, notebooks, launchd config,
reports, history, and CSV/JSON/MD outputs. It avoids the virtualenv and heavy
binary artifacts so daily snapshots stay useful and recoverable.
"""

from __future__ import annotations

import argparse
import subprocess
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parent

INCLUDE_FILES = [
    ".gitignore",
    ".vscode/settings.json",
]

INCLUDE_PATTERNS = [
    "*.py",
    "*.ipynb",
    "*.md",
    "*.sh",
    "launchd/*.plist",
    "history/**/*.csv",
    "history/**/*.json",
    "history/**/*.md",
    "reports/**/*.csv",
    "reports/**/*.json",
    "reports/**/*.md",
    "output/*.csv",
    "output/*.json",
    "output/*.md",
]

SKIP_PARTS = {
    ".git",
    ".ipynb_checkpoints",
    "__pycache__",
    "bin",
    "include",
    "lib",
    "share",
    "etc",
    "logs",
}

SKIP_SUFFIXES = {
    ".db",
    ".joblib",
    ".pyc",
    ".so",
    ".dylib",
}


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=check,
    )


def should_keep(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in SKIP_PARTS for part in rel.parts):
        return False
    if path.suffix in SKIP_SUFFIXES:
        return False
    if ".backup_" in path.name or "_backup_" in path.name:
        return False
    return path.is_file()


def collect_paths() -> list[str]:
    paths: set[Path] = set()

    for name in INCLUDE_FILES:
        path = ROOT / name
        if should_keep(path):
            paths.add(path)

    for pattern in INCLUDE_PATTERNS:
        for path in ROOT.glob(pattern):
            if should_keep(path):
                paths.add(path)

    return sorted(path.relative_to(ROOT).as_posix() for path in paths)


def git_has_staged_changes() -> bool:
    result = run_git(["diff", "--cached", "--quiet"], check=False)
    return result.returncode != 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Commit a daily local git snapshot.")
    parser.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    parser.add_argument("--message", default="")
    args = parser.parse_args()

    paths = collect_paths()
    if not paths:
        print("没有可提交的项目文件。")
        return 0

    for start in range(0, len(paths), 100):
        run_git(["add", "--", *paths[start : start + 100]])

    if not git_has_staged_changes():
        print("Git 无新增变化，跳过每日提交。")
        return 0

    message = args.message or f"daily snapshot: {args.date}"
    result = run_git(["commit", "-m", message], check=False)
    print(result.stdout.rstrip())
    if result.returncode != 0:
        return result.returncode

    print(f"每日本地 Git 快照完成：{message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
