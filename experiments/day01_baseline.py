import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.environ["GROQ_API_KEY"]
)

MODEL = os.environ["GROQ_MODEL"]

ROOT = Path(__file__).resolve().parents[1]


def generate_answer(
    question: str,
    context: str | None = None,
    temperature: float = 0.1
) -> dict:

    system_prompt = (
        "You are an HR assistant. "
        "Provide accurate answers. "
        "Do not invent company policies. "
        "If information is insufficient, say so."
    )

    if context is not None:
        user_prompt = f"""
Use the provided context to answer the question.

Context:
{context}

Question:
{question}
"""
    else:
        user_prompt = question

    start = perf_counter()

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=temperature,
        max_completion_tokens=300
    )

    latency_ms = (perf_counter() - start) * 1000

    return {
        "answer": response.choices[0].message.content,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "total_tokens": response.usage.total_tokens,
        "latency_ms": round(latency_ms, 2)
    }


question = (
    "How many annual paid leaves do "
    "Nova Technologies employees receive?"
)

context = (
    ROOT / "data" / "raw" / "leave_policy.txt"
).read_text(encoding="utf-8")


# Experiment 1: Without evidence

baseline = generate_answer(question)

print("\n--- WITHOUT CONTEXT ---")

for key, value in baseline.items():
    print(f"{key}: {value}")


# Experiment 2: With evidence

grounded = generate_answer(
    question=question,
    context=context
)

print("\n--- WITH CONTEXT ---")

for key, value in grounded.items():
    print(f"{key}: {value}")