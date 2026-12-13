#!/usr/bin/env python3
"""
04_datasets_and_experiments.py — Demonstrates datasets and experiments.

How do you know if a prompt change improves quality? You need a benchmark.
Datasets are curated sets of inputs + expected outputs. Experiments run your
pipeline against the dataset and link each trace to the corresponding item.

Shows:
  - Creating a dataset with test items (golden test set)
  - Running the pipeline against each item
  - Recording dataset-linked experiment items through the SDK runner
  - Scoring answers with a word-overlap evaluator
  - Comparing two experiments (low temp vs high temp)

UI: After running, go to Datasets (sidebar) → qa-golden-set → Runs tab.

"""

import sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import Evaluation, get_client, observe
from llm_client import workshop_ui, get_llm_client, get_model
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = get_model()

openai_client = get_llm_client()

# ---------------------------------------------------------------------------
# Step 1: Create a dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "qa-golden-set"

# Load test items from external JSON — each has {input: {question}, expected_output}
TEST_ITEMS = load_json("04_dataset_items.json")


def create_dataset():
    """Create the dataset and populate it with items.

    If the dataset already exists (from a previous run), we skip creation
    but still add items. Note: repeated runs will add duplicate items.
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
# Step 2: Define the pipeline to test
# ---------------------------------------------------------------------------

@observe(as_type="generation", name="qa-generation")
def answer_question(question: str, temperature: float = 0.3) -> str:
    """Run the QA pipeline inside the experiment item's trace."""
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

    answer = response.choices[0].message.content or ""
    langfuse.update_current_generation(
        output=answer,
        usage_details={
            "input": response.usage.prompt_tokens if response.usage else 0,
            "output": response.usage.completion_tokens if response.usage else 0,
        },
    )
    return answer


# ---------------------------------------------------------------------------
# Step 3: Run experiments
# ---------------------------------------------------------------------------

def word_overlap(*, output: str, expected_output: str, **_kwargs) -> Evaluation:
    """Score the fraction of reference words that appear in the answer."""
    expected_words = set(expected_output.lower().split())
    output_words = set(output.lower().split())
    overlap = len(expected_words & output_words) / max(len(expected_words), 1)
    return Evaluation(name="word-overlap", value=round(overlap, 2), data_type="NUMERIC")


def run_experiment(run_name: str, temperature: float):
    """Run and score every dataset item at the given temperature."""
    print(f"🧪 Running experiment '{run_name}' (temp={temperature}) ...")

    def task(*, item, **_kwargs):
        return answer_question(item.input["question"], temperature=temperature)

    result = langfuse.get_dataset(DATASET_NAME).run_experiment(
        name=run_name,
        task=task,
        evaluators=[word_overlap],
        max_concurrency=1,
        metadata={"temperature": temperature},
    )
    print(result.format(include_item_results=True))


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
    print(f"  ✅ Done! Open {workshop_ui()} →")
    print("     • Datasets (sidebar): see 'qa-golden-set' with items + runs")
    print("     • Scores (sidebar): see word-overlap scores per trace")
    print("=" * 60)
