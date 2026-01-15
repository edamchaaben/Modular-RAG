"""Verification script to test all components load correctly"""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path))

print("="*60)
print("RAG SYSTEM VERIFICATION")
print("="*60)

errors = []
warnings = []

# Test 1: Configuration
print("\n[1/5] Testing Configuration...")
try:
    from modules.config import config
    assert hasattr(config.storage, 'history_dir'), "Missing history_dir"
    assert hasattr(config.storage, 'graph_dir'), "Missing graph_dir"
    print("✓ Configuration OK")
except Exception as e:
    errors.append(f"Config: {e}")
    print(f"✗ Configuration FAILED: {e}")

# Test 2: Core Modules Import
print("\n[2/5] Testing Module Imports...")
try:
    from modules.ingestion import DocumentLoader
    from modules.chunking import TextChunker
    from modules.embeddings import EmbeddingModel
    from modules.retrieval import VectorStore
    from modules.generation import AnswerGenerator
    print("✓ All core modules import successfully")
except Exception as e:
    errors.append(f"Imports: {e}")
    print(f"✗  Import FAILED: {e}")

# Test 3: API Structure
print("\n[3/5] Testing API Structure...")
try:
    from api.main import app, components
    assert 'document_loader' in components, "Missing document_loader"
    assert 'embedding_model' in components, "Missing embedding_model"
    print("✓ API structure OK")
except Exception as e:
    errors.append(f"API: {e}")
    print(f"✗ API FAILED: {e}")

# Test 4: Utils
print("\n[4/5] Testing Utilities...")
try:
    from utils.helpers import validate_file, sanitize_filename
    test_name = sanitize_filename("test (1).pdf")
    assert test_name == "test_1.pdf", "Sanitize malfunction"
    print("✓ Utilities OK")
except Exception as e:
    errors.append(f"Utils: {e}")
    print(f"✗ Utils FAILED: {e}")

# Test 5: Dependencies
print("\n[5/5] Testing Key Dependencies...")
try:
    import torch
    import sentence_transformers
    import transformers
    import faiss
    print("✓ ML dependencies OK")
except ImportError as e:
    warnings.append(f"ML deps: {e}")
    print(f"⚠ ML dependencies missing: {e}")
    print("  Run: pip install -r requirements.txt")

# Summary
print("\n" + "="*60)
print("VERIFICATION SUMMARY")
print("="*60)

if errors:
    print(f"\n❌ ERRORS ({len(errors)}):")
    for err in errors:
        print(f"  - {err}")
else:
    print("\n✅ NO ERRORS")

if warnings:
    print(f"\n⚠️  WARNINGS ({len(warnings)}):")
    for warn in warnings:
        print(f"  - {warn}")

if not errors and not warnings:
    print("\n🎉 ALL CHECKS PASSED - System ready to run!")
    print("\nNext steps:")
    print("  1. Run: START.bat")
    print("  2. Wait 15-20 seconds")
    print("  3. Open: http://localhost:8502")
elif not errors:
    print("\n✓ Core system OK - Install dependencies to fix warnings")
else:
    print("\n✗ Fix errors before running")

print("="*60)
