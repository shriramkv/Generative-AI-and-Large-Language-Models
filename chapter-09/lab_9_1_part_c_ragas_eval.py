"""Lab 9.1, Part C (Section 9.8): score generated answers with RAGAS.

RAGAS uses a model as a judge, so scoring needs an API key. Written for and checked against
ragas 0.4; names change between versions, so if an import fails, check the RAGAS documentation.

    pip install "ragas>=0.4,<0.5" openai
    export OPENAI_API_KEY=...
    python lab_9_1_part_c_ragas_eval.py openai gpt-4o-mini

The two arguments choose the model that answers, as in Part B. The judge is set by the
JUDGE_MODEL variable; use a different, stronger model than the one being judged if you can.
`python lab_9_1_part_c_ragas_eval.py stub` builds the records offline and stops before scoring.
"""
import json, os, sys
from rag_pipeline import answer, get_backend

backend = sys.argv[1] if len(sys.argv) > 1 else "stub"
model = sys.argv[2] if len(sys.argv) > 2 else None
call_model = get_backend(backend)

test_cases = [json.loads(line) for line in open("test_cases.jsonl", encoding="utf-8")]
records = []
for case in test_cases:                    # each has a question and a reference answer
    text, hits = answer(case["question"], call_model, model=model)
    records.append({"user_input": case["question"],
                    "retrieved_contexts": [h["text"] for h in hits],
                    "response": text,
                    "reference": case["reference"]})
json.dump(records, open("ragas_records.json", "w"), indent=1)
print(f"Built {len(records)} records and saved them to ragas_records.json")
if backend == "stub":
    print("Stub answers are not worth judging; rerun with a real model to score them.")
    sys.exit()

import asyncio
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

client = AsyncOpenAI()                     # OPENAI_API_KEY; set OPENAI_BASE_URL for a local server
judge = llm_factory(os.environ.get("JUDGE_MODEL", "gpt-4o-mini"), client=client)
embed = embedding_factory("openai", model="text-embedding-3-small", client=client)
faithfulness, relevancy, recall = Faithfulness(judge), AnswerRelevancy(judge, embed), ContextRecall(judge)

async def score(r):
    q, a, c = r["user_input"], r["response"], r["retrieved_contexts"]
    results = (await faithfulness.ascore(q, a, c), await relevancy.ascore(q, a),
               await recall.ascore(q, c, r["reference"]))
    return {"question": q, **dict(zip(("faithfulness", "relevancy", "recall"), (float(x.value) for x in results)))}

async def main():
    return [await score(r) for r in records]          # one at a time, to stay inside rate limits

scores = asyncio.run(main())
json.dump(scores, open("ragas_scores.json", "w"), indent=1)
for m in ("faithfulness", "relevancy", "recall"):
    print(f"{m:13s} {sum(s[m] for s in scores) / len(scores):.2f}")
print("\nLowest faithfulness first (inspect these by hand):")
for s in sorted(scores, key=lambda s: s["faithfulness"])[:5]:
    print(f"  {s['faithfulness']:.2f}  {s['question']}")
