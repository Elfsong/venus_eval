#!/usr/bin/env python3
"""
Venus LLM Benchmark
====================
Evaluates LLM performance on:
  1. Venus (Python code generation) — measures functional correctness via test cases
  2. Venus_General_Test (general knowledge) — measures answer accuracy

Uses Google Gemini as the LLM backend.

Usage:
    python benchmark.py --api_key YOUR_GEMINI_API_KEY
    python benchmark.py --task code        # Run only code generation benchmark
    python benchmark.py --task general     # Run only general knowledge benchmark
    python benchmark.py --task all         # Run both (default)
    python benchmark.py --model gemini-2.0-flash --max_samples 100
"""

import argparse
import json
import logging
import time
from pathlib import Path

from datasets import load_dataset
from google import genai
from tqdm import tqdm

from sandbox import Sandbox

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Gemini client helpers
# ---------------------------------------------------------------------------

def create_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def call_gemini(client: genai.Client, model: str, prompt: str, max_retries: int = 3) -> str:
    """Call Gemini API with retries and exponential backoff."""
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
            )
            return response.text
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 2 ** (attempt + 1)
                logger.warning("Gemini API error (attempt %d/%d): %s — retrying in %ds",
                               attempt + 1, max_retries, e, wait)
                time.sleep(wait)
            else:
                logger.error("Gemini API failed after %d attempts: %s", max_retries, e)
                return ""


# ---------------------------------------------------------------------------
# Code generation benchmark (Venus – Python split)
# ---------------------------------------------------------------------------

CODE_PROMPT_TEMPLATE = """\
Complete the following Python3 code to solve the problem. \
Return ONLY the complete Python class implementation, no explanations.

### Problem
{content}

### Code
{prompt}
"""


def extract_code(raw_response: str) -> str:
    """Extract Python code from an LLM response that may contain markdown fences."""
    if "```python" in raw_response:
        parts = raw_response.split("```python")
        if len(parts) > 1:
            code = parts[1].split("```")[0]
            return code.strip()
    if "```" in raw_response:
        parts = raw_response.split("```")
        if len(parts) > 2:
            return parts[1].strip()
    return raw_response.strip()


def run_code_benchmark(client: genai.Client, model: str, max_samples: int | None,
                       timeout: int, output_path: Path) -> dict:
    """Run Venus Python code-generation benchmark."""
    logger.info("Loading Elfsong/Venus dataset (python3 split)…")
    ds = load_dataset("Elfsong/Venus", "python3", split="train")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    logger.info("Evaluating %d problems with model=%s", len(ds), model)

    results = []
    passed_count = 0

    for idx, instance in enumerate(tqdm(ds, desc="Code benchmark")):
        slug = instance.get("slug_name", f"problem_{idx}")

        # Build prompt
        content = instance["pretty_content"]
        if isinstance(content, list):
            content = content[0]
        code_prompt = instance["prompt"]
        full_prompt = CODE_PROMPT_TEMPLATE.format(content=content, prompt=code_prompt)

        # Generate completion
        raw = call_gemini(client, model, full_prompt)
        if not raw:
            results.append({"slug": slug, "status": "api_error", "runtime": 0})
            continue

        solution_code = extract_code(raw)

        # If the response doesn't include the prompt prefix, prepend it
        if code_prompt.strip() and code_prompt.strip().split('\n')[0] not in solution_code:
            solution_code = code_prompt + "\n" + solution_code

        # Prepare sandbox sample
        test_cases_raw = instance.get("test_cases", "[]")
        if isinstance(test_cases_raw, str):
            try:
                test_cases = json.loads(test_cases_raw)
            except json.JSONDecodeError:
                test_cases = []
        else:
            test_cases = test_cases_raw

        if not test_cases:
            results.append({"slug": slug, "status": "no_test_cases", "runtime": 0})
            continue

        sample = {
            "solution": solution_code,
            "convert_offline": instance.get("convert_offline", "def convert_offline(inputs, expected): return inputs, expected"),
            "evaluate_offline": instance.get("evaluate_offline", "def evaluate_offline(inputs, outputs, expected): return outputs == expected"),
            "entry_point": instance.get("entry_point", ""),
            "test_cases": test_cases,
            "timeout": timeout,
        }

        eval_result = Sandbox.run_sample(sample)
        is_passed = eval_result["status"] == "passed"
        if is_passed:
            passed_count += 1

        results.append({
            "slug": slug,
            "status": eval_result["status"],
            "runtime": eval_result.get("runtime", 0),
        })

        if (idx + 1) % 10 == 0:
            logger.info("Progress: %d/%d | Pass@1 so far: %.2f%%",
                        idx + 1, len(ds), passed_count / (idx + 1) * 100)

    total = len(results)
    pass_rate = passed_count / total * 100 if total else 0

    summary = {
        "benchmark": "Venus_Code_Python",
        "model": model,
        "total": total,
        "passed": passed_count,
        "pass@1": round(pass_rate, 2),
        "details": results,
    }

    output_path.write_text(json.dumps(summary, indent=2))
    logger.info("Code benchmark complete — Pass@1: %.2f%% (%d/%d)", pass_rate, passed_count, total)
    logger.info("Results saved to %s", output_path)
    return summary


# ---------------------------------------------------------------------------
# General knowledge benchmark (Venus_General_Test – test split)
# ---------------------------------------------------------------------------

GENERAL_PROMPT_TEMPLATE = """\
Answer the following question. Provide ONLY the answer, nothing else.

{question}
"""

GENERAL_MC_PROMPT_TEMPLATE = """\
Answer the following multiple-choice question. Reply with ONLY the letter of the correct choice.

{question}

{choices}
"""


def normalize(text: str) -> str:
    """Normalize text for comparison."""
    return text.strip().lower().rstrip(".")


def run_general_benchmark(client: genai.Client, model: str, max_samples: int | None,
                          output_path: Path) -> dict:
    """Run Venus_General_Test benchmark."""
    logger.info("Loading Elfsong/Venus_General_Test dataset (test split)…")
    ds = load_dataset("Elfsong/Venus_General_Test", split="test")
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    columns = ds.column_names
    logger.info("Dataset columns: %s", columns)
    logger.info("Evaluating %d questions with model=%s", len(ds), model)

    # Detect column layout
    question_col = _find_col(columns, ["question", "prompt", "input", "problem", "text"])
    answer_col = _find_col(columns, ["answer", "expected", "label", "target", "output", "response"])
    choices_col = _find_col(columns, ["choices", "options", "candidates"])

    if not question_col:
        logger.error("Cannot detect question column among: %s", columns)
        return {"error": "No question column found", "columns": columns}

    results = []
    correct_count = 0

    for idx, instance in enumerate(tqdm(ds, desc="General benchmark")):
        question = instance[question_col]
        expected_answer = instance.get(answer_col, "") if answer_col else ""

        # Build prompt depending on whether choices exist
        if choices_col and instance.get(choices_col):
            choices_data = instance[choices_col]
            if isinstance(choices_data, list):
                choices_text = "\n".join(
                    f"{chr(65 + i)}. {c}" for i, c in enumerate(choices_data)
                )
            else:
                choices_text = str(choices_data)
            prompt = GENERAL_MC_PROMPT_TEMPLATE.format(
                question=question, choices=choices_text
            )
        else:
            prompt = GENERAL_PROMPT_TEMPLATE.format(question=question)

        raw = call_gemini(client, model, prompt)
        if not raw:
            results.append({"index": idx, "correct": False, "status": "api_error"})
            continue

        predicted = raw.strip()
        is_correct = _check_answer(predicted, str(expected_answer))
        if is_correct:
            correct_count += 1

        results.append({
            "index": idx,
            "correct": is_correct,
            "predicted": predicted[:200],
            "expected": str(expected_answer)[:200],
        })

        if (idx + 1) % 10 == 0:
            logger.info("Progress: %d/%d | Accuracy so far: %.2f%%",
                        idx + 1, len(ds), correct_count / (idx + 1) * 100)

    total = len(results)
    accuracy = correct_count / total * 100 if total else 0

    summary = {
        "benchmark": "Venus_General_Test",
        "model": model,
        "total": total,
        "correct": correct_count,
        "accuracy": round(accuracy, 2),
        "details": results,
    }

    output_path.write_text(json.dumps(summary, indent=2))
    logger.info("General benchmark complete — Accuracy: %.2f%% (%d/%d)",
                accuracy, correct_count, total)
    logger.info("Results saved to %s", output_path)
    return summary


def _find_col(columns: list[str], candidates: list[str]) -> str | None:
    """Find the first matching column name from candidates."""
    col_lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in col_lower:
            return col_lower[cand.lower()]
    return None


def _check_answer(predicted: str, expected: str) -> bool:
    """Check if the predicted answer matches the expected answer."""
    pred_norm = normalize(predicted)
    exp_norm = normalize(expected)

    # Exact match
    if pred_norm == exp_norm:
        return True

    # Check if expected is contained in predicted (for short answers)
    if exp_norm and exp_norm in pred_norm:
        return True

    # For single-letter multiple choice answers
    if len(exp_norm) == 1 and exp_norm.isalpha():
        if pred_norm.startswith(exp_norm) and (
            len(pred_norm) == 1 or not pred_norm[1].isalpha()
        ):
            return True

    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Venus LLM Benchmark — evaluate Gemini on code generation and general knowledge"
    )
    parser.add_argument("--api_key", type=str, default=None,
                        help="Gemini API key (or set GEMINI_API_KEY env var)")
    parser.add_argument("--model", type=str, default="gemini-2.0-flash",
                        help="Gemini model name (default: gemini-2.0-flash)")
    parser.add_argument("--task", type=str, choices=["code", "general", "all"], default="all",
                        help="Which benchmark to run (default: all)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max number of samples to evaluate (default: all)")
    parser.add_argument("--timeout", type=int, default=30,
                        help="Timeout in seconds for code execution (default: 30)")
    parser.add_argument("--output_dir", type=str, default="results",
                        help="Directory to save results (default: results)")
    args = parser.parse_args()

    import os
    api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        parser.error("Provide --api_key or set GEMINI_API_KEY environment variable")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = create_client(api_key)
    summaries = {}

    if args.task in ("code", "all"):
        code_output = output_dir / "venus_code_results.json"
        summaries["code"] = run_code_benchmark(
            client, args.model, args.max_samples, args.timeout, code_output
        )

    if args.task in ("general", "all"):
        general_output = output_dir / "venus_general_results.json"
        summaries["general"] = run_general_benchmark(
            client, args.model, args.max_samples, general_output
        )

    # Print final summary
    print("\n" + "=" * 60)
    print("VENUS BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Model: {args.model}")
    print("-" * 60)

    if "code" in summaries:
        s = summaries["code"]
        print(f"[Code Generation]  Pass@1: {s['pass@1']}%  ({s['passed']}/{s['total']})")

    if "general" in summaries:
        s = summaries["general"]
        print(f"[General Knowledge] Accuracy: {s['accuracy']}%  ({s['correct']}/{s['total']})")

    print("=" * 60)


if __name__ == "__main__":
    main()
