import json
import time

import dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.rate_limiters import InMemoryRateLimiter

from rag_answer import answer

dotenv.load_dotenv()


class Verdict(BaseModel):
    reason: str = Field(description="One or two sentences explaining the score")
    score: int = Field(ge=1, le=5, description="1 = very poor, 5 = perfect")


rate_limiter = InMemoryRateLimiter(requests_per_second=0.15)

judge_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    rate_limiter=rate_limiter,
)
judge = judge_llm.with_structured_output(Verdict, method="json_schema", strict=True)

CORRECTNESS = """You are grading an answer from a medical RAG assistant.
Compare the ANSWER with the REFERENCE answer.
5 = says everything important in the reference, nothing wrong.
3 = partly right, or misses important points.
1 = wrong, contradicts the reference, or refuses when the reference has an answer.
If the reference says there is not enough information,
give 5 only if the answer also says it doesn't have enough information.

QUESTION: {question}
REFERENCE: {reference}
ANSWER: {answer}"""

GROUNDEDNESS = """You are checking an answer from a medical RAG assistant.
Is every claim in the ANSWER supported by the SOURCES?
5 = every claim is in the sources (saying "not enough information" counts as grounded).
3 = some claims are not in the sources.
1 = mostly made up, or contradicts the sources.

SOURCES:
{context}

ANSWER: {answer}"""


def run_answer_eval(path="golden.json"):
    golden = json.load(open(path, encoding="utf-8"))
    rows = []
    for item in golden:
        start = time.perf_counter()
        text, context = answer(item["question"])
        latency = time.perf_counter() - start
        correct = judge.invoke(CORRECTNESS.format(
            question=item["question"], reference=item["reference_answer"], answer=text))
        grounded = judge.invoke(GROUNDEDNESS.format(context=context, answer=text))
        rows.append({"question": item["question"], "answer": text,
                     "correctness": correct.score, "correct_reason": correct.reason,
                     "groundedness": grounded.score, "grounded_reason": grounded.reason,
                     "latency": latency})
        print(f"{correct.score} {grounded.score}  {item['question']}")
    n = len(rows)
    correctness = sum(r["correctness"] for r in rows) / n
    groundedness = sum(r["groundedness"] for r in rows) / n
    print(f"\nCorrectness {correctness:.2f} / 5 | Groundedness {groundedness:.2f} / 5")
    for r in rows:
        if r["correctness"] <= 3 or r["groundedness"] <= 3:
            print(f"\nLOW: {r['question']}\n  correctness: {r['correct_reason']}"
                  f"\n  groundedness: {r['grounded_reason']}")
    json.dump(rows, open("answer_results.json", "w", encoding="utf-8"), indent=2)
    return correctness, groundedness


if __name__ == "__main__":
    run_answer_eval()
