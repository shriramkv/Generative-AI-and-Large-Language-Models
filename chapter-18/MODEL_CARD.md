# Model card: the display reader of Capstone C

**What it does.** Reads one of eight error codes (E1 to E8) from a picture of 96 by 64 pixels, or answers "none of these".

**What it is not for.** Other devices, other displays, real photographs. It has seen only pictures drawn by `panels.py`.

**Training.** 7,200 artificial pictures: good, blurred, dark and with glare. One in six shows a code of another device.

**Results on pictures it had not seen** (1,000 of each kind; limit for the confidence 0.74)

| Kind | Right | Passed to a person | Wrong code shown |
|---|---|---|---|
| Good | 99.7% | 0.3% | 0.0% |
| Blurred | 98.2% | 2.9% | 0.1% |
| Dark | 92.1% | 16.4% | 0.8% |
| Glare | 98.7% | 1.3% | 0.7% |
| Unknown code | not possible | 100% | 0.0% |

**Known limits.** The unknown codes in the test are built from the same strokes as those in the training. Pictures of something completely different were not tested.

**Personal data.** None.

**Who answers for it.** Write a name here, not a team.
