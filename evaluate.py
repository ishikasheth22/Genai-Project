# evaluate.py

import json
import os
import re
from ragpipeline import rag_pipeline
from litellm import completion

# -------- CONFIG --------
LLM_MODEL = "gemini/gemma-3-27b-it"



# -------- JUDGE FUNCTION --------
def judge(question, expected, predicted):
    prompt = f"""
You are a strict evaluator.

Return ONLY a single digit:
1 = correct
0 = incorrect

Do NOT explain.

Question: {question}
Expected Answer: {expected}
Model Answer: {predicted}
"""

    response = completion(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    output = response["choices"][0]["message"]["content"]

    # Extract first 0 or 1 safely
    match = re.search(r"[01]", output)

    if match:
        return int(match.group())
    else:
        return 0  # safe fallback


# -------- MAIN EVALUATION --------
def run_eval():
    with open("golden_dataset.json", "r") as f:
        dataset = json.load(f)

    results = []
    correct = 0

    for item in dataset:
        question = item["question"]
        expected = item["expected_answer"]
        is_negative = item["is_negative"] == "True"

        predicted, sources = rag_pipeline(question)

        # Handle negative examples
        if is_negative:
            score = 1 if "NOT IN CONTEXT" in predicted else 0
        else:
            score = judge(question, expected, predicted)

        if score == 1:
            correct += 1

        results.append({
            "question": question,
            "predicted": predicted,
            "expected": expected,
            "score": score,
            "sources": sources
        })

        print(f"Q: {question}")
        print(f"Score: {score}")
        print("-" * 50)

    accuracy = correct / len(dataset)

    print(f"\n✅ Accuracy: {accuracy:.2f}")

    with open("test_results.json", "w") as f:
        json.dump({
            "accuracy": accuracy,
            "results": results
        }, f, indent=4)

    print("Saved to test_results.json")


# -------- RUN --------
if __name__ == "__main__":
    run_eval()