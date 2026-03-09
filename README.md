# Vietnamese Legal Document Analysis System

A production-ready RAG (Retrieval-Augmented Generation) system for analyzing Vietnamese legal documents, specifically designed to identify questionable elements and compliance issues in contracts and legal agreements.

## Features

- **Document Analysis**: Automatically analyzes legal documents for potential issues
- **Source Attribution**: Provides detailed sources for each finding with confidence levels
- **Legal Compliance**: Cross-references against Vietnamese legal database
- **Comprehensive Reporting**: Generates detailed JSON reports with findings and recommendations

## Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Environment Setup

Create a `.env` file with your API keys:

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### Usage

1. Place your documents in `./test_data/documents/` (supports .docx format)
2. Run the analysis:

```bash
python document_analyzer.py --input_dir ./test_data/documents/ --output analysis_report.json
```

### Example Output

The system generates a comprehensive JSON report including:

```json
{
  "analysis_timestamp": "2026-03-09",
  "total_documents_processed": 1,
  "documents": [
    {
      "document_title": "HĐ Cty VLXD Biên Hoà - 2026",
      "total_chunks": 15,
      "total_findings": 8,
      "questionable_elements": [
        {
          "category": "contract_validity",
          "element_text": "Điều khoản về thời hạn hiệu lực chưa được quy định rõ ràng",
          "severity": "medium",
          "sources": [
            {
              "title": "Legal Reference #1",
              "source_file": "251_quy_trinh_xuat_hoa_don_thanh_toan_va_luan_chuyen_chung_tu.json",
              "chunk_content": "Điều 502 Bộ luật Dân sự 2015 quy định...",
              "confidence_level": 0.8
            }
          ]
        }
      ],
      "analysis_summary": {
        "total_findings": 8,
        "severity_breakdown": {"high": 1, "medium": 6, "low": 1},
        "categories_covered": ["contract_validity", "financial_terms"],
        "recommendations": ["Nên bổ sung hoặc làm rõ các điều khoản còn thiếu"]
      }
    }
  ]
}
```

## Analysis Categories

The system analyzes documents across five key legal categories:

1. **Contract Validity** - Legal compliance and mandatory clauses
2. **Financial Terms** - Payment terms and financial obligations
3. **Liability & Responsibility** - Dispute resolution and liability clauses
4. **Legal Compliance** - Adherence to Vietnamese law requirements
5. **Rights & Obligations** - Balance of rights between parties

## Architecture

- **Retrieval System**: Enhanced semantic search with document relationships
- **Legal Database**: 2,966 indexed Vietnamese legal document chunks
- **LLM Integration**: GPT-4o-mini for analysis and evaluation
- **Source Attribution**: Confidence-weighted source citations

## Project Structure

```
law_validation/
├── document_analyzer.py      # Main analysis script
├── retrieval_optimizer_v2.py # Enhanced retrieval system
├── evaluate_generation_fixed.py # Evaluation utilities
├── chroma_db/               # Vector database
├── law_data/               # Legal document corpus
├── test_data/
│   └── documents/          # Input documents directory
├── requirements.txt         # Python dependencies
└── .env                    # Environment variables
```

## Performance

- **Accuracy**: 7.7/10 average score across 50 test cases
- **Critical Failure Rate**: <6% (down from 16%)
- **Processing Speed**: ~5-8 seconds per document analysis

## API Reference

### document_analyzer.py

#### process_documents(input_dir, output_file)
Process all documents in the input directory and generate analysis report.

**Parameters:**
- `input_dir` (str): Path to directory containing .docx documents
- `output_file` (str): Path for JSON output report

## Contributing

This system was optimized through extensive evaluation and testing. Key improvements include:

- Document relationship mapping for decision replacements
- Enhanced metadata search for signer/author queries
- Expanded synonym dictionary for technical legal terms
- Confidence-weighted source attribution

## License

Internal use - Vietnamese legal document analysis system.

This will:
- Load all JSON files from `law_data/`
- Process and re-chunk content
- Generate embeddings
- Index in ChromaDB (`./chroma_db/`)

### Query the Database

Test retrieval with a sample query:

```bash
python query.py
```

Modify `query.py` to change the query text.

## Chunking Strategy

- **Size**: 800 characters (~160 words) with 200-character overlap
- **Splitting**: Semantic-aware using RecursiveCharacterTextSplitter with Vietnamese separators (\n\n, \n, . , space)
- **Optimization**: Improved latency (0.019s avg) and potential precision over previous fixed-size chunks

## Legal Structure Support

Handles Vietnamese legal hierarchy:
- Document > Part > Chapter > Section > Article > Clause > Point

Chunks include `hierarchy_path` for context-aware retrieval.

## Performance Benchmarks

**Latest Results (Optimized Chunking)**:
- **Latency**: 0.019s average query time (embedding: 0.018s, search: 0.001s)
- **Accuracy**: 44% keyword matching on test queries
- **Collection Size**: 2,966 chunks from 41 documents

**Improvements from Chunking Optimization**:
- 52% reduction in average latency
- Better semantic boundaries for more precise retrieval
- Overlap ensures context continuity across chunks

## Data Source

Documents sourced from Vietnamese legal corpora, pre-processed into JSON format with chunking.

## Retrieval Evaluation

**Purpose**: Assess RAG system quality using two complementary methods:

1. **Ground-Truth Similarity Evaluation**:
   - Measures semantic similarity between queries and retrieved documents
   - Uses multilingual embeddings (paraphrase-multilingual-mpnet-base-v2)
   - Provides quantitative baseline metrics

2. **LLM-Judged Relevance Evaluation**:
   - Assesses whether retrieved documents actually answer the question
   - Scores on 0-10 scale with expert explanations
   - Uses OpenRouter API for scalable evaluation

**Test Dataset**:
- 290 test cases across 6 document categories
- Includes Easy, Medium, and Hard difficulty levels
- Covers single-document and cross-document queries

**Usage**:
```bash
# Quick evaluation (20 random test cases)
python evaluate_retrieval.py --sample 20

# Medium evaluation (50 test cases, ~2-3 min)
python evaluate_retrieval.py --sample 50 -o evaluation_50.txt

# Full evaluation (290 test cases, ~10 min)
python evaluate_retrieval.py

# Custom sample and output
python evaluate_retrieval.py --sample 30 -o custom_eval.txt
```

**Latest Results (50-case sample)**:
- Average Ground-Truth Similarity: **0.776** (±0.073)
- Average LLM Relevance Score: **6.64/10**
- Answer Finding Rate: **60%**
- Excellent Results (9-10): 36%
- Good Results (7-8): 24%
- Irrelevant (0-2): 16%

**Output Files**:
- `retrieval_evaluation_report.txt` - Full detailed evaluation
- `evaluation_50_cases.txt` - 50-case sample evaluation
- `evaluate_retrieval.py` - Main evaluation script
- `evaluation_summary.py` - Quick summary display

**Purpose**: Check input documents against legal rules in the vector database to detect missing/wrong elements.

**Usage**:
```bash
# Validate a single document
python validate.py input_doc.docx -o output.txt

# Validate all .docx files in a directory
python validate.py test_data -o batch_report.txt

# With default output (validation_report.txt)
python validate.py input_doc.docx
```

**Command-line options**:
- `input_doc`: Path to input .docx file or directory containing .docx files (required)
- `-o, --output`: Output file path (optional, default: validation_report.txt)
- `-h, --help`: Show help message

**Features**:
- Extracts text from Word documents
- Queries vector DB for relevant legal rules
- LLM-powered analysis for compliance checking
- Structured report with suspect parts and legal extractions