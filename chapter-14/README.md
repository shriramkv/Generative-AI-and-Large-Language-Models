# Chapter 14: LLMOps, Deploying GenAI to Production

Experiments and a lab on what it takes to run a model in production. Everything runs offline.

- `serving_sim.py`: static against continuous batching, and waiting times on a busy server.
- `speculative_decoding.py`: the MiniGPT of Chapter 5 with a table of counts as its draft.
- `quantise_minigpt.py`, `prune_minigpt.py`: what fewer bits and fewer weights cost.
- `semantic_cache_experiment.py`: why a cache of similar questions is dangerous. Needs `wordllama`.
- `cost_model.py`: the cost of one conversation, step by step.
- `release_statistics.py`: how often alarms and release gates decide wrongly.
- `eval_gate.py`, `prompts/`: a release gate that compares two prompts on the Chapter 9 questions. Exits non-zero to block a release.
- `lab/`: an OpenAI-compatible service with limits, a cache, logs and metrics, and a load test.

```bash
python eval_gate.py --baseline prompts/support_v7.txt --candidate prompts/support_v8.txt   # blocks
python eval_gate.py --baseline prompts/support_v7.txt --candidate prompts/support_v9.txt   # ships

cd lab
uvicorn llm_service:app --port 8080     # in one terminal
python loadtest.py                      # in another
```

The `.json` files hold the runs printed in the book.
