#!/usr/bin/env python3
"""
Quick test script for the document analyzer system.
"""

import os
import sys
from pathlib import Path
from config import PathConfig

def test_document_analyzer():
    """Test the document analyzer with the example document."""

    # Check if example document exists
    doc_path = PathConfig.DOCUMENTS_DIR / "HĐ Cty VLXD Biên Hoà - 2026.docx"
    if not doc_path.exists():
        print(f"❌ Example document not found. Please ensure the document exists in {PathConfig.DOCUMENTS_DIR}/")
        return False

    print("✅ Example document found")

    # Check if required modules can be imported
    try:
        from document_analyzer import process_documents
        print("✅ Document analyzer module imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import document analyzer: {e}")
        return False

    try:
        from retrieval_optimizer_v2 import hybrid_query
        print("✅ Retrieval optimizer imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import retrieval optimizer: {e}")
        return False

    # Test basic functionality
    try:
        # Quick test of retrieval system
        ids, docs, metas = hybrid_query("test query", top_k=1)
        print("✅ Retrieval system working")
    except Exception as e:
        print(f"❌ Retrieval system test failed: {e}")
        return False

    print("\n🎉 All tests passed! The system is ready to use.")
    print("\nTo run the analysis:")
    print(f"python document_analyzer.py --input_dir {PathConfig.DOCUMENTS_DIR} --output analysis_report.json")

    return True

if __name__ == "__main__":
    success = test_document_analyzer()
    sys.exit(0 if success else 1)