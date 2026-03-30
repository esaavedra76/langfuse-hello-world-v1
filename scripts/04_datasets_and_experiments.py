#!/usr/bin/env python3
"""
04_datasets_and_experiments.py — Demonstrates datasets and experiments.

Shows:
  - Creating a dataset with test items
  - Running your pipeline against the dataset
  - Logging experiment results linked to dataset items
  - Comparing experiment runs in the UI
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()

# ---------------------------------------------------------------------------
# Step 1: Create a dataset
# ---------------------------------------------------------------------------
DATASET_NAME = "qa-golden-set"

TEST_ITEMS = [
    {
        "input": {"question": "What is Python?"},
        "expected_output": "Python is a high-level, interpreted programming language known for its readability.",
    },
    {
        "input": {"question": "What is Docker?"},
        "expected_output": "Docker is a platform for building, shipping, and running applications in containers.",
    },
    {
        "input": {"question": "What is REST?"},
        "expected_output": "REST is an architectural style for designing networked applications using HTTP methods.",
    },
    {
        "input": {"question": "What is Git?"},
        "expected_output": "Git is a distributed version control system for tracking changes in source code.",
    },
    {
        "input": {"question": "What is Kubernetes?"},
        "expected_output": "Kubernetes is an open-source container orchestration platform for automating deployment and scaling.",
    },
]


def create_dataset():
    """Create the dataset and populate it with items."""
    print(f"📊 Creating dataset '{DATASET_NAME}' ...")
    try:
        langfuse.api.datasets.create(name=DATASET_NAME, description="Golden QA test set for evaluating answer quality.")
    except Exception:
        print(f"   Dataset '{DATASET_NAME}' already exists, adding items.")

    for i, item in enumerate(TEST_ITEMS):
        langfuse.api.dataset_items.create(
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
def answer_question(question: str, temperature: float = 0.3) -> tuple[str, str]:
    """The pipeline function we want to evaluate. Returns (answer, trace_id)."""
    trace_id = langfuse.get_current_trace_id()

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
    return answer, trace_id


# ---------------------------------------------------------------------------
# Step 3: Run experiments
# ---------------------------------------------------------------------------
def run_experiment(run_name: str, temperature: float):
    """Run the pipeline against every dataset item and link results."""
    print(f"🧪 Running experiment '{run_name}' (temp={temperature}) ...")

    items = langfuse.api.dataset_items.list(dataset_name=DATASET_NAME).data

    for item in items:
        question = item.input["question"]
        expected = item.expected_output

        # Run the pipeline (this creates a trace)
        output, trace_id = answer_question(question, temperature=temperature)

        # Flush so the trace is persisted before linking
        langfuse.flush()

        # Link this trace to the dataset item as an experiment run
        langfuse.api.dataset_run_items.create(
            run_name=run_name,
            dataset_item_id=item.id,
            trace_id=trace_id,
        )

        # Simple similarity score: check if key words overlap
        expected_words = set(expected.lower().split())
        output_words = set(output.lower().split())
        overlap = len(expected_words & output_words) / max(len(expected_words), 1)
        score = round(overlap, 2)

        # Attach the score to the trace
        langfuse.create_score(
            trace_id=trace_id,
            name="word-overlap",
            value=score,
            data_type="NUMERIC",
            comment=f"Word overlap with expected output: {score}",
        )

        print(f"   Q: {question}")
        print(f"   A: {output[:120]}...")
        print(f"   Score (word overlap): {score}\n")

    print(f"✅ Experiment '{run_name}' complete.\n")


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
    print("     • Datasets: see 'qa-golden-set' with 5 items")
    print("     • Traces: see traces tagged from experiments")
    print("=" * 60)
