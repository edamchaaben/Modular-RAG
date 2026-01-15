import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

print("Testing imports...")

try:
    print("1. Testing config...")
    from modules.config import config
    print("✓ Config OK")
except Exception as e:
    print(f"✗ Config failed: {e}")
    import traceback
    traceback.print_exc()

try:
    print("\n2. Testing main.py import...")
    from api.main import app
    print("✓ Main.py OK")
except Exception as e:
    print(f"✗ Main.py failed: {e}")
    import traceback
    traceback.print_exc()

print("\nDone!")
