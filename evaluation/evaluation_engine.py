"""
Evaluation Engine for Generation Quality Assessment

This module contains functions for evaluating answer generation quality using
semantic similarity metrics and LLM-as-a-judge evaluation.
"""

import json
import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI

# Try absolute imports first, fall back to relative imports
try:
    from app.config import APIConfig, ModelConfig
except ImportError:
    from ..app.config import APIConfig, ModelConfig

import openai

# Initialize models and clients
embedding_model = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')
client = OpenAI(
    api_key=APIConfig.OPENROUTER_API_KEY,
    base_url=APIConfig.OPENROUTER_BASE_URL
)


def load_test_cases(csv_path: str) -> List[Dict]:
    """Load test cases from CSV file."""
    try:
        df = pd.read_csv(csv_path, header=None, dtype=str)
        test_cases = []

        for idx, row in df.iterrows():
            if pd.isna(row[0]) or str(row[0]).startswith('Nhóm') or str(row[0]).strip() == '':
                continue

            if 'ID' in str(row[0]) or 'Câu hỏi' in str(row[0]):
                continue

            try:
                test_id = int(str(row[0]).strip())
                query = str(row[1]).strip().strip('"') if pd.notna(row[1]) else ""
                ground_truth = str(row[2]).strip().strip('"') if pd.notna(row[2]) else ""
                chunk_id = str(row[3]).strip() if pd.notna(row[3]) else ""
                difficulty = str(row[4]).strip() if pd.notna(row[4]) else ""

                if query and ground_truth:
                    test_cases.append({
                        'id': test_id,
                        'query': query,
                        'ground_truth': ground_truth,
                        'expected_chunk_id': chunk_id,
                        'difficulty': difficulty
                    })
            except (ValueError, IndexError):
                continue

        return test_cases
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return []


def generate_answer(query: str, retrieved_docs: List[str]) -> str:
    """Generate answer using LLM based on retrieved documents."""
    retrieved_context = '\n\n'.join(retrieved_docs[:3])  # Use top 3 docs

    prompt = "Bạn là chuyên gia pháp luật Việt Nam. Dựa trên các tài liệu pháp luật dưới đây, hãy trả lời câu hỏi một cách ngắn gọn và chính xác.\n\n"
    prompt += "CÂU HỎI:\n" + query + "\n\n"
    prompt += "TÀI LIỆU LIÊN QUAN:\n" + retrieved_context + "\n\n"
    prompt += "HƯỢNG DẪN:\n"
    prompt += "- Trả lời bằng tiếng Việt\n"
    prompt += "- Nếu câu hỏi không thể trả lời từ tài liệu, hãy nói 'Không tìm thấy thông tin liên quan'\n"
    prompt += "- Giữ câu trả lời ngắn gọn (50-150 từ)\n"
    prompt += "- Trích dẫn quy định cụ thể nếu có\n"
    prompt += "\nCÂU TRẢ LỜI:"

    try:
        response = client.chat.completions.create(
            model=APIConfig.DEFAULT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=ModelConfig.MAX_TOKENS_GENERATION,
            temperature=ModelConfig.TEMPERATURE_GENERATION
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error generating answer: {str(e)}"


def calculate_semantic_similarity(reference: str, generated: str) -> Dict:
    """Calculate various semantic similarity metrics."""
    ref_embedding = embedding_model.encode(reference)
    gen_embedding = embedding_model.encode(generated)

    # Cosine similarity
    cosine_sim = util.pytorch_cos_sim(ref_embedding, gen_embedding).item()

    # Token-based F1 (simple word overlap)
    ref_tokens = set(reference.lower().split())
    gen_tokens = set(generated.lower().split())

    if not ref_tokens or not gen_tokens:
        f1_score = 0.0
    else:
        common = ref_tokens.intersection(gen_tokens)
        precision = len(common) / len(gen_tokens) if gen_tokens else 0
        recall = len(common) / len(ref_tokens) if ref_tokens else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'cosine_similarity': max(0, cosine_sim),
        'token_f1': f1_score,
        'overlap_ratio': len(ref_tokens.intersection(gen_tokens)) / max(len(ref_tokens.union(gen_tokens)), 1)
    }


def evaluate_answer_with_llm(query: str, reference: str, generated: str) -> Dict:
    """Use LLM to judge answer quality."""
    prompt = "Bạn là chuyên gia đánh giá chất lượng câu trả lời pháp luật. Hãy so sánh câu trả lời được tạo ra với câu trả lời tham chiếu.\n\n"
    prompt += "CÂU HỎI:\n" + query + "\n\n"
    prompt += "CÂU TRẢ LỜI THAM CHIẾU:\n" + reference + "\n\n"
    prompt += "CÂU TRẢ LỜI ĐƯỢC TẠO RA:\n" + generated + "\n\n"
    prompt += "TIÊU CHÍ ĐÁNH GIÁ:\n"
    prompt += "1. Độ chính xác (0-10): Câu trả lời có đúng theo pháp luật không?\n"
    prompt += "2. Độ hoàn thiện (0-10): Câu trả lời có trình bày đầy đủ các điểm chính?\n"
    prompt += "3. Clarity (0-10): Câu trả lời có rõ ràng và dễ hiểu?\n"
    prompt += "4. Độ tương tự (0-10): Câu trả lời có tương tự với tham chiếu?\n\n"
    prompt += "Trả lời dưới dạng JSON với các key: accuracy, completeness, clarity, similarity, overall_score, feedback"

    try:
        response = client.chat.completions.create(
            model=APIConfig.DEFAULT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=ModelConfig.MAX_TOKENS_EVALUATION,
            temperature=ModelConfig.TEMPERATURE_EVALUATION
        )

        response_text = response.choices[0].message.content

        # Parse JSON
        try:
            json_start = response_text.find('{')
            json_end = response_text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response_text[json_start:json_end]
                result = json.loads(json_str)
                return {
                    'accuracy': min(10, max(0, result.get('accuracy', 5))),
                    'completeness': min(10, max(0, result.get('completeness', 5))),
                    'clarity': min(10, max(0, result.get('clarity', 5))),
                    'similarity': min(10, max(0, result.get('similarity', 5))),
                    'overall_score': min(10, max(0, result.get('overall_score', 5))),
                    'feedback': result.get('feedback', '')
                }
        except:
            pass

        # Fallback
        return {
            'accuracy': 5,
            'completeness': 5,
            'clarity': 5,
            'similarity': 5,
            'overall_score': 5,
            'feedback': 'Error parsing LLM response'
        }

    except Exception as e:
        return {
            'accuracy': -1,
            'completeness': -1,
            'clarity': -1,
            'similarity': -1,
            'overall_score': -1,
            'feedback': 'LLM Error'
        }


def evaluate_generation(test_cases: List[Dict], sample_size: int = None) -> Dict:
    """Evaluate answer generation quality."""
    if sample_size:
        import random
        from config import EvaluationConfig
        random.seed(EvaluationConfig.RANDOM_SEED)  # Changed seed for different sample
        test_cases = random.sample(test_cases, min(sample_size, len(test_cases)))

    results = {
        'test_cases': [],
        'metrics': {}
    }

    semantic_similarities = []
    llm_scores = {
        'accuracy': [],
        'completeness': [],
        'clarity': [],
        'similarity': [],
        'overall': []
    }

    print(f"Evaluating {len(test_cases)} test cases...")

    for test_case in test_cases:
        test_id = test_case['id']
        query = test_case['query']
        reference = test_case['ground_truth']

        # Retrieve relevant documents
        from retrieval_engine import hybrid_query
        ids, docs, metas = hybrid_query(query, top_k=5)

        # Generate answer
        generated = generate_answer(query, docs)

        # Calculate semantic similarity
        sem_sim = calculate_semantic_similarity(reference, generated)
        semantic_similarities.append(sem_sim)

        # LLM evaluation
        llm_eval = evaluate_answer_with_llm(query, reference, generated)

        for key in llm_scores:
            if key == 'overall':
                llm_scores['overall'].append(llm_eval['overall_score'])
            else:
                llm_scores[key].append(llm_eval[key])

        results['test_cases'].append({
            'id': test_id,
            'query': query,
            'reference': reference,
            'generated': generated,
            'retrieved_docs': docs[:3],
            'semantic_similarity': sem_sim,
            'llm_evaluation': llm_eval,
            'difficulty': test_case.get('difficulty', 'Unknown')
        })

    # Calculate metrics
    avg_cosine_sim = np.mean([s['cosine_similarity'] for s in semantic_similarities])
    avg_f1 = np.mean([s['token_f1'] for s in semantic_similarities])
    avg_overlap = np.mean([s['overlap_ratio'] for s in semantic_similarities])

    results['metrics'] = {
        'total_evaluated': len(test_cases),
        'semantic_similarity': {
            'avg_cosine': avg_cosine_sim,
            'std_cosine': np.std([s['cosine_similarity'] for s in semantic_similarities]),
            'avg_token_f1': avg_f1,
            'avg_overlap_ratio': avg_overlap
        },
        'llm_evaluation': {
            'avg_accuracy': np.mean(llm_scores['accuracy']),
            'avg_completeness': np.mean(llm_scores['completeness']),
            'avg_clarity': np.mean(llm_scores['clarity']),
            'avg_similarity': np.mean(llm_scores['similarity']),
            'avg_overall': np.mean(llm_scores['overall']),
            'std_overall': np.std(llm_scores['overall'])
        },
        'score_distribution': {
            'excellent': sum(1 for s in llm_scores['overall'] if s >= 8),
            'good': sum(1 for s in llm_scores['overall'] if 6 <= s < 8),
            'fair': sum(1 for s in llm_scores['overall'] if 4 <= s < 6),
            'poor': sum(1 for s in llm_scores['overall'] if s < 4)
        }
    }

    return results


def generate_report(results: Dict, output_file: str = "generation_evaluation_report.txt"):
    """Generate comprehensive evaluation report."""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("GENERATION QUALITY EVALUATION REPORT\n")
        f.write("Reference-Based Evaluation with Semantic Similarity & LLM-as-a-Judge\n")
        f.write("=" * 80 + "\n\n")

        # Metrics summary
        metrics = results['metrics']
        f.write("EVALUATION METRICS SUMMARY\n")
        f.write("-" * 80 + "\n\n")

        f.write("SEMANTIC SIMILARITY METRICS:\n")
        f.write("  Avg Cosine Similarity:     {:.3f} +/- {:.3f}\n".format(
            metrics['semantic_similarity']['avg_cosine'],
            metrics['semantic_similarity']['std_cosine']))
        f.write("  Avg Token F1 Score:        {:.3f}\n".format(metrics['semantic_similarity']['avg_token_f1']))
        f.write("  Avg Overlap Ratio:         {:.3f}\n".format(metrics['semantic_similarity']['avg_overlap_ratio']))
        f.write("\nLLM EVALUATION SCORES (0-10):\n")
        llm_metrics = metrics['llm_evaluation']
        f.write("  Avg Accuracy:              {:.2f}/10\n".format(llm_metrics['avg_accuracy']))
        f.write("  Avg Completeness:          {:.2f}/10\n".format(llm_metrics['avg_completeness']))
        f.write("  Avg Clarity:               {:.2f}/10\n".format(llm_metrics['avg_clarity']))
        f.write("  Avg Similarity to Reference: {:.2f}/10\n".format(llm_metrics['avg_similarity']))
        f.write("  Avg Overall Score:         {:.2f}/10 +/- {:.2f}\n\n".format(
            llm_metrics['avg_overall'],
            llm_metrics['std_overall']))

        f.write("SCORE DISTRIBUTION:\n")
        dist = metrics['score_distribution']
        total = sum(dist.values())
        f.write("  Excellent (8-10):   {} ({:.1f}%)\n".format(dist['excellent'], 100*dist['excellent']/total))
        f.write("  Good (6-8):         {} ({:.1f}%)\n".format(dist['good'], 100*dist['good']/total))
        f.write("  Fair (4-6):         {} ({:.1f}%)\n".format(dist['fair'], 100*dist['fair']/total))
        f.write("  Poor (0-4):         {} ({:.1f}%)\n\n".format(dist['poor'], 100*dist['poor']/total))

        # Detailed test results
        f.write("=" * 80 + "\n")
        f.write("DETAILED TEST RESULTS\n")
        f.write("=" * 80 + "\n\n")

        for i, test in enumerate(results['test_cases'], 1):
            f.write("Test #{} - Difficulty: {}\n".format(test['id'], test['difficulty']))
            f.write("-" * 80 + "\n")
            f.write("Query: {}\n\n".format(test['query']))
            f.write("Reference:\n{}\n\n".format(test['reference']))
            f.write("Generated:\n{}\n\n".format(test['generated']))
            f.write("Semantic Similarity:\n")
            sem = test['semantic_similarity']
            f.write("  Cosine Similarity: {:.3f}\n".format(sem['cosine_similarity']))
            f.write("  Token F1: {:.3f}\n".format(sem['token_f1']))
            f.write("  Overlap Ratio: {:.3f}\n".format(sem['overlap_ratio']))
            f.write("\nLLM Evaluation:\n")
            llm = test['llm_evaluation']
            f.write("  Accuracy: {}/10\n".format(llm['accuracy']))
            f.write("  Completeness: {}/10\n".format(llm['completeness']))
            f.write("  Clarity: {}/10\n".format(llm['clarity']))
            f.write("  Similarity: {}/10\n".format(llm['similarity']))
            f.write("  Overall: {}/10\n".format(llm['overall_score']))
            f.write("  Feedback: {}\n".format(llm['feedback']))
            f.write("=" * 80 + "\n\n")

    print("Report saved to {}".format(output_file))