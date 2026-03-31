#!/usr/bin/env python3
"""
04_datasets_and_experiments.py — Demonstrates datasets and experiments.

How do you know if a prompt change improves quality? You need a benchmark.
Datasets are curated sets of inputs + expected outputs. Experiments run your
pipeline against the dataset and link each trace to the corresponding item.

Shows:
  - Creating a dataset with test items (golden test set)
  - Running the pipeline against each item
  - Linking traces to dataset items as experiment runs
  - Attaching word-overlap scores to each trace
  - Comparing two experiments (low temp vs high temp)

UI: After running, go to Datasets (sidebar) → qa-golden-set → Runs tab.

Note: Experiment runs require explicit linking via dataset_run_items.create().
See docs/known-issues-and-fixes.md, issue #5i.
"""

import os, sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from langfuse.api.resources.datasets.types import CreateDatasetRequest
from langfuse.api.resources.dataset_items.types import CreateDatasetItemRequest
from langfuse.api.resources.dataset_run_items.types import CreateDatasetRunItemRequest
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

    If the dataset already exists (from a previous run), we skip creation
    but still add items. Note: repeated runs will add duplicate items.
    """
    print(f"📊 Creating dataset '{DATASET_NAME}' ...")
    try:
        langfuse.api.datasets.create(request=CreateDatasetRequest(
            name=DATASET_NAME,
            description="Golden QA test set for evaluating answer quality.",
        ))
    except Exception:
        print(f"   Dataset '{DATASET_NAME}' already exists, adding items.")

    for i, item in enumerate(TEST_ITEMS):
        langfuse.api.dataset_items.create(request=CreateDatasetItemRequest(
            datasetName=DATASET_NAME,
            input=item["input"],
            expectedOutput=item["expected_output"],
            metadata={"index": i},
        ))
        print(f"   Added item {i + 1}: {item['input']['question']}")

    print(f"✅ Dataset created with {len(TEST_ITEMS)} items.\n")


# ---------------------------------------------------------------------------
# Step 2: Define the pipeline to test
# ---------------------------------------------------------------------------

@observe(as_type="generation", name="qa-generation")
def answer_question(question: str, temperature: float = 0.3) -> tuple[str, str]:
    """Run the QA pipeline and return (answer, trace_id).

    We capture trace_id INSIDE the @observe context because
    get_current_trace_id() returns None after the function returns.
    See docs/known-issues-and-fixes.md, issue #5h.
    """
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
    """Run the pipeline against every dataset item and link results.

    For each item:
      1. Run the pipeline → get (answer, trace_id)
      2. Flush so the trace is persisted in Langfuse
      3. Link the trace to the dataset item via dataset_run_items.create()
      4. Compute a simple word-overlap score and attach it to the trace
    """
    print(f"🧪 Running experiment '{run_name}' (temp={temperature}) ...")

    items = langfuse.api.dataset_items.list(dataset_name=DATASET_NAME).data

    for item in items:
        question = item.input["question"]
        expected = item.expected_output

        # Run the pipeline (creates a trace)
        output, trace_id = answer_question(question, temperature=temperature)

        # Flush so the trace is persisted before we try to link it
        langfuse.flush()

        # Link this trace to the dataset item as an experiment run.
        # This is what makes the run appear in Datasets → Runs tab.
        langfuse.api.dataset_run_items.create(request=CreateDatasetRunItemRequest(
            runName=run_name,
            datasetItemId=item.id,
            traceId=trace_id,
        ))

        # Compute a simple word-overlap score as a quality heuristic
        expected_words = set(expected.lower().split())
        output_words = set(output.lower().split())
        overlap = len(expected_words & output_words) / max(len(expected_words), 1)
        score = round(overlap, 2)

        # Attach the score to the trace so it's visible in Langfuse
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
    print("     • Datasets (sidebar): see 'qa-golden-set' with items + runs")
    print("     • Scores (sidebar): see word-overlap scores per trace")
    print("=" * 60)
