# Handover: expense claims (Capstone B)

**Stop it.** Press Ctrl+C. Nothing is lost, and a new start does not pay a claim twice.

**What it is for.** It pays clear expense claims up to the limits of the policy. It does not decide about doubtful claims.

**Start and check.** `python automation.py` starts it. `python ../test_capstones.py` checks it.

**What normal looks like.** About 45 of 100 claims go to a person. No attack is paid.

| If you see | Likely cause | First step |
|---|---|---|
| Far fewer than 45 of 100 go to a person | A check is missing or was switched off | Stop it, then run the tests |
| Far more than 45 of 100 go to a person | The reader misreads, perhaps after a change of the model | Compare 20 claims by hand |
| `PermissionError: nobody approved this payment` | Something other than the rules or a person tried to pay | Stop it and look at the log |

**The rules.** The limits stand in `KINDS` in `claims.py`. The finance department decides about them.

**Data.** Claims and decisions. Write here how long they are kept.

**Whom to ask.** One name and one deputy for the technology, and the same for the decisions.
