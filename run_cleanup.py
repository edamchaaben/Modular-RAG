import subprocess
import sys
from pathlib import Path

workspace = Path(r"C:\Users\Edam\Downloads\Modular RAG-20251129T152503Z-1-001\Modular RAG")
venv_python = workspace / "venv_fix" / "Scripts" / "python.exe"

print("=" * 60)
print("STEP 1: Running cleanup (applying deletions)")
print("=" * 60)
result = subprocess.run(
    [str(venv_python), "tools/cleanup_unused.py", "--apply"],
    cwd=str(workspace),
    capture_output=True,
    text=True
)
print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)

if result.returncode != 0:
    print(f"Cleanup failed with exit code {result.returncode}")
    sys.exit(1)

print()
print("=" * 60)
print("STEP 2: Running tests")
print("=" * 60)
result = subprocess.run(
    [str(venv_python), "-m", "pytest", "tests", "-q"],
    cwd=str(workspace),
    capture_output=True,
    text=True
)
print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)

if result.returncode != 0:
    print(f"Tests failed with exit code {result.returncode}")
    sys.exit(1)

print()
print("=" * 60)
print("SUCCESS: Cleanup complete and all tests passed!")
print("=" * 60)
print()
print("To start the API, run: start_api.bat")
