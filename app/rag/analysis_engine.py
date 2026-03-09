"""
Analysis Engine for Vietnamese Legal Documents

This module contains the core analysis functions for identifying questionable elements
in legal documents using RAG and LLM evaluation.
"""

import json
from typing import List, Dict, Tuple
from datetime import datetime
from pathlib import Path
from ..config import APIConfig, PathConfig, AnalysisConfig
import openai
from .retrieval_optimizer_v2 import query_relevant_rules

# Initialize OpenAI client
client = openai.OpenAI(
    api_key=APIConfig.OPENROUTER_API_KEY,
    base_url=APIConfig.OPENROUTER_BASE_URL
)


def build_document_id_mapping(law_data_dir: str = None) -> Dict[str, str]:
    """Build mapping from document_id to source file name."""
    if law_data_dir is None:
        law_data_dir = str(PathConfig.LAW_DATA_DIR)

    mapping = {}

    if not Path(law_data_dir).exists():
        return mapping

    for file_path in Path(law_data_dir).glob("*.json"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            doc_id = data.get('document_id')
            source_file = data.get('source_file')
            if doc_id and source_file:
                # Remove .md extension if present and add .json
                source_file = source_file.replace('.md', '.json')
                mapping[doc_id] = source_file
        except Exception:
            continue

    return mapping


# Global mapping cache
DOCUMENT_ID_MAPPING = None


def extract_questionable_elements(analysis_text: str, category: str, rules_results: Dict, doc_id_mapping: Dict[str, str]) -> List[Dict]:
    """Extract questionable elements from analysis text."""
    findings = []

    # Keywords that indicate potential issues
    issue_keywords = [
        "cần lưu ý", "rủi ro", "thiếu", "không rõ", "có thể", "nên", "đề xuất",
        "chưa đầy đủ", "cần bổ sung", "không tuân thủ", "vi phạm", "mâu thuẫn"
    ]

    sentences = analysis_text.split('.')

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        # Check if sentence contains issue indicators
        has_issue = any(keyword in sentence.lower() for keyword in issue_keywords)

        if has_issue:
            finding = {
                "category": category,
                "element_text": sentence,
                "severity": "medium",  # Could be enhanced with LLM classification
                "sources": []
            }

            # Add source information
            if rules_results and 'documents' in rules_results and 'metadatas' in rules_results:
                for i, (doc, meta) in enumerate(zip(rules_results['documents'][0][:2], rules_results['metadatas'][0][:2])):  # Top 2 sources
                    # Extract source file name from metadata using document_id mapping
                    document_id = meta.get('document_id', '')
                    source_file = doc_id_mapping.get(document_id, 'Unknown Source')

                    # Fallback: try to extract from hierarchy_path or other fields
                    if source_file == 'Unknown Source':
                        hierarchy_path = meta.get('hierarchy_path', '')
                        if hierarchy_path and '/' in hierarchy_path:
                            source_file = hierarchy_path.split('/')[0]

                    source_info = {
                        "title": f"Legal Reference #{i+1}",
                        "source_file": source_file,
                        "chunk_content": doc[:500] + "..." if len(doc) > 500 else doc,
                        "confidence_level": 0.8 - (i * 0.1)  # Decreasing confidence for lower ranked results
                    }
                    finding["sources"].append(source_info)

            findings.append(finding)

    return findings


def generate_analysis_summary(findings: List[Dict], doc_title: str) -> Dict:
    """Generate a summary of the analysis."""
    summary = {
        "document_title": doc_title,
        "total_findings": len(findings),
        "severity_breakdown": {
            "high": 0,
            "medium": 0,
            "low": 0
        },
        "categories_covered": set(),
        "recommendations": []
    }

    for finding in findings:
        severity = finding.get("severity", "medium")
        summary["severity_breakdown"][severity] += 1
        summary["categories_covered"].add(finding["category"])

    summary["categories_covered"] = list(summary["categories_covered"])

    # Generate recommendations based on findings
    if summary["severity_breakdown"]["high"] > 0:
        summary["recommendations"].append("Cần xem xét lại các vấn đề nghiêm trọng trước khi ký kết")
    if summary["severity_breakdown"]["medium"] > 0:
        summary["recommendations"].append("Nên bổ sung hoặc làm rõ các điều khoản còn thiếu")
    if summary["total_findings"] == 0:
        summary["recommendations"].append("Hợp đồng có vẻ đầy đủ và tuân thủ pháp luật")

    return summary


def analyze_document_for_issues(doc_text: str, doc_title: str, doc_id_mapping: Dict[str, str]) -> Dict:
    """
    Analyze a document for questionable elements using predefined legal queries.
    """
    analysis_results = {
        "document_title": doc_title,
        "total_chunks": 0,
        "questionable_elements": [],
        "analysis_summary": {}
    }

    # Predefined legal analysis queries based on common Vietnamese legal issues
    legal_queries = AnalysisConfig.ANALYSIS_CATEGORIES

    all_findings = []

    for category_key, category_info in legal_queries.items():
        try:
            # Get relevant legal rules and context
            rules_text, rules_results = query_relevant_rules(doc_text, top_k=AnalysisConfig.TOP_K_DOCUMENTS)

            # Generate analysis for this aspect
            analysis_prompt = f"""
            Dựa trên tài liệu hợp đồng và các quy định pháp luật liên quan, hãy phân tích:

            HỢNG HỎI PHÂN TÍCH: {category_info['query']}

            NỘI DUNG HỢNG ĐỒNG:
            {doc_text[:2000]}...

            QUY ĐỊNH PHÁP LUẬT LIÊN QUAN:
            {rules_text}

            Hãy chỉ ra:
            1. Các điểm mạnh trong hợp đồng
            2. Các điểm cần lưu ý hoặc có thể có rủi ro
            3. Các đề xuất cải thiện nếu có

            Trả lời bằng tiếng Việt, ngắn gọn và cụ thể.
            """

            response = client.chat.completions.create(
                model=APIConfig.DEFAULT_MODEL,
                messages=[{"role": "user", "content": analysis_prompt}],
                max_tokens=800,
                temperature=0.2
            )

            analysis_text = response.choices[0].message.content.strip()

            # Extract potential issues from the analysis
            issues = extract_questionable_elements(analysis_text, category_info['display_name'], rules_results, doc_id_mapping)

            all_findings.extend(issues)

        except Exception as e:
            print(f"Error analyzing {category_key}: {str(e)}")
            continue

    analysis_results["questionable_elements"] = all_findings
    analysis_results["total_findings"] = len(all_findings)

    # Generate summary
    analysis_results["analysis_summary"] = generate_analysis_summary(all_findings, doc_title)

    return analysis_results


def process_documents_batch(input_dir: str, output_file: str):
    """Process all documents in the input directory."""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory {input_dir} does not exist")

    # Build document ID to source file mapping
    doc_id_mapping = build_document_id_mapping(str(PathConfig.LAW_DATA_DIR))
    print(f"Built mapping for {len(doc_id_mapping)} documents")

    all_results = {
        "analysis_timestamp": datetime.now().isoformat(),
        "total_documents_processed": 0,
        "documents": []
    }

    # Process each document
    for doc_file in input_path.glob("*.docx"):
        print(f"Processing document: {doc_file.name}")

        try:
            # Extract text
            from text_processing import extract_text_from_docx
            doc_text = extract_text_from_docx(str(doc_file))

            # Analyze document
            analysis_result = analyze_document_for_issues(doc_text, doc_file.stem, doc_id_mapping)

            all_results["documents"].append(analysis_result)
            all_results["total_documents_processed"] += 1

            print(f"✓ Completed analysis for {doc_file.name} - Found {analysis_result['total_findings']} findings")

        except Exception as e:
            print(f"✗ Error processing {doc_file.name}: {str(e)}")
            continue

    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n📊 Analysis complete! Results saved to {output_file}")
    print(f"📄 Documents processed: {all_results['total_documents_processed']}")
    print(f"🔍 Total findings: {sum(doc['total_findings'] for doc in all_results['documents'])}")