from argparse import Namespace
import os
import shutil
from pathlib import Path

# Paths to keep
KEEP_DIRS: set[str] = {
    'src',
    'tests',
    'venv_fix',
}
KEEP_FILES: set[str] = {
    'requirements.txt',
    'README.md',
}

# Additional patterns to remove (logs, caches, large artifacts)
REMOVE_PATTERNS: list[str] = [
    '*.log', '*.txt', '*.md',  # will filter by allowlist below
]

ALLOW_MD: set[str] = {
    'README.md', 'FINAL_README.md', 'QUICKSTART.md'
}
ALLOW_TXT: set[str] = {
    'requirements.txt'
}

EXCLUDE_DIRS: set[str] = {
    '.vscode',
    '__pycache__',
    '.pytest_cache'
}


def find_candidates(root: Path):
    """Find files and folders that are likely unused for lightweight runtime."""
    candidates = []

    for item: Path in root.iterdir():
        name: str = item.name
        if item.is_dir():
            if name in KEEP_DIRS or name in EXCLUDE_DIRS:
                continue
            # Heuristic: keep 'data' but clean its contents except vector_store.pkl
            if name == 'data':
                # skip removal of data dir
                continue
            candidates.append(item)
        else:
            if name in KEEP_FILES:
                continue
            # keep key docs
            if name.endswith('.md') and name in ALLOW_MD:
                continue
            if name.endswith('.txt') and name in ALLOW_TXT:
                continue
            # otherwise mark as candidate
            candidates.append(item)
    return candidates


def run_cleanup(root: Path, apply: bool = False) -> None:
    candidates = find_candidates(root)
    print(f"Found {len(candidates)} candidate items to remove.")
    for item in candidates:
        print(f" - {item}")
    if not apply:
        print("Dry-run only. To apply deletions: cleanup_unused.py --apply")
        return
    # Apply deletions
    for item in candidates:
        try:
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink(missing_ok=True)
            print(f"Removed: {item}")
        except Exception as exc:
            print(f"Failed to remove {item}: {exc}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Clean unused files for lightweight runtime')
    parser.add_argument('--apply', action='store_true', help='Apply deletions (not just dry-run)')
    args: Namespace = parser.parse_args()

    root: Path = Path(__file__).resolve().parents[1]
    run_cleanup(root, apply=args.apply)
