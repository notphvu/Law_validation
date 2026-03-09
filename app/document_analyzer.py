#!/usr/bin/env python3
"""
Document Analysis System for Vietnamese Legal Documents

This system analyzes legal documents for questionable elements by:
1. Extracting text from input documents
2. Chunking and indexing the content
3. Analyzing for potential issues using RAG and LLM evaluation
4. Providing detailed analysis with sources and confidence levels

Usage:
    python document_analyzer.py --input_dir ./test_data/documents/ --output analysis_report.json
"""

import os
import json
import argparse
from typing import List, Dict, Tuple
from pathlib import Path
import docx
from datetime import datetime
from dotenv import load_dotenv
from .config import APIConfig, PathConfig, AnalysisConfig, RetrievalConfig
from .rag.text_processing import extract_text_from_docx, chunk_document
from .rag.analysis_engine import analyze_document_for_issues, process_documents_batch

# Load environment variables
load_dotenv()


def process_documents(input_dir: str, output_file: str):
    """Process all documents in the input directory."""
    process_documents_batch(input_dir, output_file)
    parser = argparse.ArgumentParser(description="Analyze legal documents for questionable elements")
    parser.add_argument(
        "--input_dir",
        default=str(PathConfig.DOCUMENTS_DIR),
        help="Directory containing documents to analyze"
    )
    parser.add_argument(
        "--output",
        default="analysis_report.json",
        help="Output file for analysis results"
    )

    args = parser.parse_args()

    try:
        process_documents(args.input_dir, args.output)
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1

    return 0
