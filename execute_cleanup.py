"""Direct cleanup execution"""
import os
import shutil
from pathlib import Path

# Paths to keep
KEEP_DIRS = {'src', 'tests', 'venv_fix', 'tools', 'data'}
KEEP_FILES = {'requirements.txt', 'README.md'}

# Additional patterns to keep
ALLOW_MD = {'README.md', 'FINAL_README.md', 'QUICKSTART.md'}
ALLOW_TXT = {'requirements.txt'}

EXCLUDE_DIRS = {'.vscode', '__pycache__', '.pytest_cache', '.git'}

root = Path(__file__).parent
candidates = []

print("Scanning for unused files...")
for item in root.iterdir():
    name = item.name
    if item.is_dir():
        if name in KEEP_DIRS or name in EXCLUDE_DIRS:
            continue
        candidates.append(item)
    else:
        if name in KEEP_FILES:
            continue
        if name.endswith('.md') and name in ALLOW_MD:
            continue
        if name.endswith('.txt') and name in ALLOW_TXT:
            continue
        if name.startswith('execute_') or name == 'run_cleanup.py':
            continue
        candidates.append(item)

print(f"\nFound {len(candidates)} items to remove:")
for item in candidates:
    print(f"  - {item.name}")

print("\n🗑️  Deleting files...")
removed_count = 0
for item in candidates:
    try:
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink(missing_ok=True)
        print(f"✓ Removed: {item.name}")
        removed_count += 1
    except Exception as exc:
        print(f"✗ Failed to remove {item.name}: {exc}")

print(f"\n✅ Cleanup complete! Removed {removed_count}/{len(candidates)} items.")

# Now run tests
print("\n" + "="*60)
print("Running tests...")
print("="*60)
import subprocess
result = subprocess.run(
    [str(root / "venv_fix" / "Scripts" / "python.exe"), "-m", "pytest", "tests", "-q"],
    cwd=root,
    capture_output=True,
    text=True
)
print(result.stdout)
if result.stderr:
    print(result.stderr)
print(f"\nTest exit code: {result.returncode}")
if result.returncode == 0:
    print("✅ All tests passed!")
else:
    print("❌ Some tests failed!")
