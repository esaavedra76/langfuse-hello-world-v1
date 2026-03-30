#!/usr/bin/env python3
"""
04_datasets_and_experiments.py — Demonstrates datasets and experiments (SDK v4).

How do you know if a prompt change improves quality? You need a benchmark.
Datasets are curated sets of inputs + expected outputs. Experiments run your
pipeline against the dataset and link each trace to the corresponding item.

Shows:
  - Creating a dataset with test items (golden test set)
  - Running experiments with langfuse.run_experiment()
  - Automatic trace linking to dataset items
  - Evaluator functions for scoring (word-overlap heuristic)
  - Comparing two experiments (low temp vs high temp)

UI: After running, go to Datasets (sidebar) → qa-golden-set → Runs tab.
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from ollama_client import OllamaClient
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()

# ---------------------------------------------------------------------------
# Step 1: Create a dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "qa-golden-set"

# Load test items from external JSON — each has {input: {question}, expected_output}
TEST_ITEMS = load_json("04_dataset_items.json")


def create_dataset():
    """Create the dataset and populate it with items.

    SDK v4 uses langfuse.create_dataset() and langfuse.create_dataset_item()
    as top-level methods (no more langfuse.api.datasets.*).
    """
    print(f"📊 Creating dataset '{DATASET_NAME}' ...")
    try:
        langfuse.create_dataset(
            name=DATASET_NAME,
            description="Golden QA test set for evaluating answer quality.",
        )
    except Exception:
        print(f"   Dataset '{DATASET_NAME}' already exists, adding items.")

    for i, item in enumerate(TEST_ITEMS):
        langfuse.create_dataset_item(
            dataset_name=DATASET_NAME,
            input=item["input"],
            expected_output=item["expected_output"],
            metadata={"index": i},
        )
        print(f"   Added item {i + 1}: {item['input']['question']}")

    print(f"✅ Dataset created with {len(TEST_ITEMS)} items.\n")


# ---------------------------------------------------------------------------
# Step 2: Define the task and evaluator for run_experiment()
# ---------------------------------------------------------------------------

@observe(as_type="generation", name="qa-generation")
def answer_question(question: str, temperature: float = 0.3) -> str:
    """Run the QA pipeline and return the answer."""
    messages = [
        {"role": "system", "content": load_prompt("04_qa_experiment_system.txt")},
        {"role": "user", "content": question},
    ]

    langfuse.update_current_generation(model=MODEL, input=messages)

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=100,
        temperature=temperature,
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(
        output=answer,
        usage_details={
            "input": response.usage.prompt_tokens if response.usage else 0,
            "output": response.usage.completion_tokens if response.usage else 0,
        },
    )
    return answer


def word_overlap_evaluator(*, output, expected_output, **kwargs):
    """Compute word-overlap score between output and expected output.

    Evaluator functions for run_experiment() receive keyword arguments:
      - input: the dataset item's input
      - output: the task function's return value
      - expected_output: the dataset item's expected output
      - metadata: the dataset item's metadata

    Must return a dict (or list of dicts) with 'name', 'value', and
    optionally 'data_type' and 'comment'.
    """
    if not expected_output or not output:
        return {"name": "word-overlap", "value": 0.0, "data_type": "NUMERIC"}

    expected_words = set(str(expected_output).lower().split())
    output_words = set(str(output).lower().split())
    overlap = len(expected_words & output_words) / max(len(expected_words), 1)
    score = round(overlap, 2)

    return {
        "name": "word-overlap",
        "value": score,
        "data_type": "NUMERIC",
        "comment": f"Word overlap with expected output: {score}",
    }


# ---------------------------------------------------------------------------
# Step 3: Run experiments using langfuse.run_experiment()
# ---------------------------------------------------------------------------

def run_experiment(run_name: str, temperature: float):
    """Run the pipeline against every dataset item using run_experiment().

    SDK v4's run_experiment() automatically:
      - Runs the task function on each dataset item
      - Traces all executions
      - Links traces to dataset items
      - Runs evaluators and attaches scores
    """
    print(f"🧪 Running experiment '{run_name}' (temp={temperature}) ...")

    dataset = langfuse.get_dataset(DATASET_NAME)

    def task(*, item, **kwargs):
        question = item.input["question"]
        answer = answer_question(question, temperature=temperature)
        print(f"   Q: {question}")
        print(f"   A: {answer[:120]}...\n")
        return answer

    result = langfuse.run_experiment(
        name=run_name,
        data=dataset.items,
        task=task,
        evaluators=[word_overlap_evaluator],
        max_concurrency=1,  # Sequential for demo clarity
    )

    print(f"✅ Experiment '{run_name}' complete.\n")
    return result


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 04: Datasets & Experiments")
    print("=" * 60)

    create_dataset()

    # Run two experiments with different temperatures to compare
    run_experiment("low-temp-v1", temperature=0.1)
    run_experiment("high-temp-v1", temperature=0.9)

    langfuse.flush()

    print("=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Datasets (sidebar): see 'qa-golden-set' with items + runs")
    print("     • Scores (sidebar): see word-overlap scores per trace")
    print("=" * 60)
