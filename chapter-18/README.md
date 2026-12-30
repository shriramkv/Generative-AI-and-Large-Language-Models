# Chapter 18: Capstone Projects

Three complete projects that run on an ordinary laptop, without an API key. All documents, claims, people and photographs are invented.

| Folder | Project | Main programs |
|---|---|---|
| `capstone_a` | Enterprise knowledge assistant: searches, cites, respects access rights, admits what it does not know | `hybrid_rag_experiment.py`, `assistant.py`, `evaluate.py` |
| `capstone_b` | Expense claims: four agents, checks in code, a person for doubtful cases | `claims.py`, `automation.py` |
| `capstone_c` | Reads an error code from a photograph and answers with a signed record | `panels.py`, `see.py` (training), `support.py` |

`test_capstones.py` holds 18 tests, and `break_it.py` breaks the code in 14 ways to test the tests. `MODEL_CARD.md` and `HANDOVER.md` are examples to copy.

## Run

```bash
pip install numpy torch pillow wordllama "tokenizers<1.0" rank_bm25 cryptography
python test_capstones.py
cd capstone_a && python evaluate.py && python assistant.py && cd ..
cd capstone_b && python automation.py && cd ..
cd capstone_c && python support.py && cd ..
python break_it.py
```

Everything together takes about five minutes. The trained network of Capstone C is included (`eye.pt`). `python see.py` trains it again in about four minutes. The `.json` files hold the results printed in the book.

## Good to know

- Capstone B uses simple stand-ins for a language model: a reader that misreads 3 of 100 claims, and a decider that believes what a claim says about itself.
- The test of Capstone A is small (34 questions). It cannot separate the three ways of searching, and the chapter explains why.
- Do not use these programs for real payments or real customers without your own tests.
