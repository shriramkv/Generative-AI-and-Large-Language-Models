# Chapter 15: Security, Safety and Guardrails

These programs measure **defences**. The attempts are simple templates against the small, fictional application in this folder. Attack only this application, or systems whose owner has given you written permission.

- `courier_app.py`: a courier assistant whose controls can be switched on one at a time. Its built-in model obeys every instruction that it can read, which is the worst case.
- `run_lab.py`: 54 attempts at five goals and 24 honest requests against each build. Exits with an error if the checks in code let one attack through, so it can serve as a release gate.
- `filter_statistics.py`: a learned filter, what it misses, and why most alarms are false.
- `personal_data.py`: masking personal data with patterns and a check digit, and what that misses. All numbers are invented.
- `memorise_secret.py`: how repetition makes a small language model remember a secret. Needs `torch`, about 12 minutes on a CPU.

```bash
python run_lab.py
python filter_statistics.py
python personal_data.py
```

The `.json` files hold the runs printed in the book. The lesson: a rule in the prompt can be argued away, and a check in code cannot.
