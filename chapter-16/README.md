# Chapter 16: Ethics, Governance and Regulation

All applicants, postal areas and letters in this folder are invented. Everything runs offline.

## Files

| File | What it does | Time |
|---|---|---|
| `weat_experiment.py` | Tests associations in word embeddings (WEAT) with a permutation test | seconds |
| `loan_fairness.py` | Compares three definitions of fairness, then shows why hiding the group does not remove a bias | seconds |
| `names_in_tokens.py` | Counts the tokens of Indian and English names; four significance tests | seconds |
| `content_credentials.py` | A signed record for a picture, and six ways to break it or lie with it | instant |
| `text_watermark.py` | Marks generated text with a secret key, detects it, then damages it | about 3 minutes |
| `loan_letters.py`, `run_audit.py` | Lab 16.1: change only the area and compare the letters | seconds |

`mini_gpt.py`, `minigpt.pt` and `input.txt` are the small model of Chapter 5, used by `text_watermark.py`.

## Run

```bash
pip install numpy scikit-learn wordllama "tokenizers<1.0" torch cryptography
python run_audit.py
```

`run_audit.py` ends with exit code 1 if the released build treats areas differently, so it can serve as a release gate. The `.json` files hold the results printed in the book.

These programs teach methods of measurement. Their results describe small models and invented data, not real people or real banks.
