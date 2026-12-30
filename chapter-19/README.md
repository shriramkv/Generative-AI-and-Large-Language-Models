# Chapter 19: The Future of Generative AI

Four small programs behind the numbers in this chapter. Everything runs offline, and all data are invented or computed.

| File | What it shows | Time |
|---|---|---|
| `test_time_compute.py` | The textbook curve: majority voting over N independent attempts, computed exactly | instant |
| `voting_reality.py` | The same with correlated attempts, hopeless questions and an imperfect checker | seconds |
| `small_and_large.py` | A small and a large network on the same task, and a cascade between them | about 3 minutes |
| `surrogate.py` | A network that imitates a physics simulation, and where it stops being reliable | about 1 minute |

`panels.py` is the picture generator of Chapter 18, used by `small_and_large.py`.

## Run

```bash
pip install numpy torch
python test_time_compute.py
python voting_reality.py
python small_and_large.py
python surrogate.py
```

The `.json` files hold the results printed in the book. The two training programs reproduce closely but not to the last digit, We reran everything in a fresh copy of the repository: every number came out identical, and only the millisecond timings differ from machine to machine.
