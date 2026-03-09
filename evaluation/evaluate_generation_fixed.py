import os
import csv
import json
import re
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
from dotenv import load_dotenv
from tqdm import tqdm
from ..app.config import APIConfig, PathConfig, ModelConfig, EvaluationConfig
from .evaluation_engine import load_test_cases, generate_answer, calculate_semantic_similarity, evaluate_answer_with_llm, evaluate_generation, generate_report

# Load environment variables
load_dotenv()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate generation quality using reference-based metrics")
    parser.add_argument("--csv", default=str(EvaluationConfig.TEST_DATA_FILE), help="Path to test data CSV")
    parser.add_argument("--sample", type=int, default=EvaluationConfig.DEFAULT_SAMPLE_SIZE, help="Number of test cases to sample")
    parser.add_argument("--output", default="generation_evaluation_report.txt", help="Output report file")
    
    args = parser.parse_args()
    
    print("Loading test cases...")
    test_cases = load_test_cases(args.csv)
    print("Loaded {} test cases".format(len(test_cases)))
    
    if not test_cases:
        print("No test cases found. Exiting.")
        exit(1)
    
    print("\nEvaluating generation quality...")
    results = evaluate_generation(test_cases, sample_size=args.sample)
    
    print("\nGenerating report...")
    generate_report(results, args.output)
    
    # Print summary
    print("\n" + "=" * 80)
    print("GENERATION QUALITY EVALUATION SUMMARY")
    print("=" * 80)
    metrics = results['metrics']
    print("\nTotal Tests: {}".format(metrics['total_evaluated']))
    print("\nSemantic Similarity (Cosine): {:.3f}".format(metrics['semantic_similarity']['avg_cosine']))
    print("Token F1 Score: {:.3f}".format(metrics['semantic_similarity']['avg_token_f1']))
    print("\nLLM Overall Score: {:.2f}/10".format(metrics['llm_evaluation']['avg_overall']))
    print("Accuracy: {:.2f}/10".format(metrics['llm_evaluation']['avg_accuracy']))
    print("Completeness: {:.2f}/10".format(metrics['llm_evaluation']['avg_completeness']))
    print("Clarity: {:.2f}/10".format(metrics['llm_evaluation']['avg_clarity']))
    print("\nExcellent (8-10): {} ({:.1f}%)".format(
        metrics['score_distribution']['excellent'],
        100*metrics['score_distribution']['excellent']/metrics['total_evaluated']))
    print("Good (6-8): {} ({:.1f}%)".format(
        metrics['score_distribution']['good'],
        100*metrics['score_distribution']['good']/metrics['total_evaluated']))
    print("=" * 80)
