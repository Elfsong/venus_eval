# venus_eval
The evaluation example of Venus Benchmark

## Overview

This benchmark evaluates LLMs on two tasks using datasets from the [Venus](https://huggingface.co/datasets/Elfsong/Venus) benchmark family:

1. **Code Generation** (`Elfsong/Venus`, python3 split) — Generates Python solutions for programming problems and evaluates functional correctness by executing against test cases. Reports **Pass@1**.
2. **General Knowledge** (`Elfsong/Venus_General_Test`, test split) — Evaluates answer accuracy on general knowledge questions. Reports **Accuracy**.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Run both benchmarks
python benchmark.py --api_key YOUR_GEMINI_API_KEY

# Or use environment variable
export GEMINI_API_KEY=YOUR_GEMINI_API_KEY
python benchmark.py

# Run only code generation benchmark
python benchmark.py --task code

# Run only general knowledge benchmark
python benchmark.py --task general

# Limit number of samples and choose model
python benchmark.py --model gemini-2.0-flash --max_samples 50

# Adjust code execution timeout (seconds)
python benchmark.py --timeout 60
```

## Results

Results are saved to the `results/` directory as JSON files:
- `venus_code_results.json` — Code generation results with per-problem pass/fail status
- `venus_general_results.json` — General knowledge results with per-question accuracy
