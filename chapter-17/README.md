# Chapter 17: GenAI in the Enterprise and Society: Case Studies

All companies, payments, patients, fields and students in this folder are invented. Everything runs offline. Nothing here is financial or medical advice.

## Files

| File | What it does | Time |
|---|---|---|
| `roi_model.py` | A transparent business case with a sensitivity analysis | instant |
| `roi_uncertainty.py` | The same case with ranges, a slow start, and the value of a pilot | seconds |
| `fraud_threshold.py` | Where should a bank set the alarm for suspicious payments? | under a minute |
| `note_check.py` | Compares a drafted medical summary with its source, by rules | seconds |
| `crop_yield.py` | One yield model, three tests, three very different results | about a minute |
| `quiz_items.py` | Finds faulty test questions from the answers of the class | seconds |
| `pilot_design.py` | Why volunteers and "the best of fifty" exaggerate success | seconds |

## Run

```bash
pip install numpy scikit-learn
python roi_model.py
python roi_uncertainty.py
```

The `.json` files hold the results printed in the book. To test your own project, change the numbers in the `Case` class of `roi_model.py` and the table `RANGES` at the top of `roi_uncertainty.py`.
