"""
Text Processing Module for Vietnamese Legal Documents

This module handles text extraction from various document formats and text chunking.
"""

import os
from typing import List
from pathlib import Path
import docx


def extract_text_from_docx(file_path: str) -> str:
    """Extract text content from a DOCX file."""
    try:
        doc = docx.Document(file_path)
        full_text = []

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                full_text.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        full_text.append(cell.text.strip())

        return '\n'.join(full_text)
    except Exception as e:
        raise Exception(f"Error extracting text from {file_path}: {str(e)}")


def chunk_document(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split document into overlapping chunks."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        # Find a good breaking point (sentence end)
        if end < len(text):
            # Look for sentence endings within the last 100 characters
            search_end = min(end + 100, len(text))
            sentence_end = text.rfind('.', end, search_end)
            if sentence_end != -1:
                end = sentence_end + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move start position with overlap
        start = end - overlap

    return chunks


def load_document_text(file_path: str) -> str:
    """Load and extract text from a document file."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Document file not found: {file_path}")

    if file_path.suffix.lower() == '.docx':
        return extract_text_from_docx(str(file_path))
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def validate_document_file(file_path: str) -> bool:
    """Validate that a document file exists and is readable."""
    try:
        path = Path(file_path)
        return path.exists() and path.is_file() and path.suffix.lower() == '.docx'
    except:
        return False