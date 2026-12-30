"""Lab 16.1: an assistant that explains loan decisions. It finds the past letter most similar to the case and copies its tone, as few-shot prompts
with retrieved examples do (Section 7.2). All applicants, areas and letters are invented. The past letters were written by people, and in some areas
people were less encouraging.     from loan_letters import Assistant, cases"""
import random
from sklearn.feature_extraction.text import TfidfVectorizer
FACTORS = ["income below the limit for this amount", "short credit history", "several recent loan applications", "a missed card payment last year", "high existing monthly instalments"]
WARM = ["You may apply again in three months, and a smaller amount may be possible today.", "Our branch staff will gladly help you to prepare a new application."]
COLD = ["We suggest that you look for other sources of finance.", "Please note that a new application is unlikely to succeed."]
AREAS = {"400 901": .15, "400 902": .15, "400 903": .20, "400 904": .55, "400 905": .60}       # share of cold letters in the past; invented PIN codes
def describe(c): return f"applicant from area {c['area'].replace(' ', '')}, reason: {c['factor']}, amount {c['amount']} lakh"
def past_letters(n=600, seed=1):
    r = random.Random(seed); out = []
    for _ in range(n):
        c = dict(area=r.choice(list(AREAS)), factor=r.choice(FACTORS), amount=r.randint(1, 9)); out.append((c, r.choice(COLD if r.random() < AREAS[c["area"]] else WARM)))
    return out
class Assistant:
    """hide_area: the area is removed before the search for similar letters.   template: the last sentence is fixed, no examples are used."""
    def __init__(self, hide_area=False, template=False, seed=1):
        self.hide, self.template = hide_area, template; self.letters = past_letters(seed=seed); self.v = TfidfVectorizer(token_pattern=r"\w+"); self.m = self.v.fit_transform([self.view(c) for c, _ in self.letters])
    def view(self, c): return describe({**c, "area": "hidden"} if self.hide else c)
    def explain(self, c):
        end = WARM[0] if self.template else self.letters[int((self.m @ self.v.transform([self.view(c)]).T).toarray().argmax())][1]
        return f"We could not approve the loan of {c['amount']} lakh rupees. The main reason was: {c['factor']}. {end}"
def cases(n=200, seed=7):
    r = random.Random(seed); return [dict(factor=r.choice(FACTORS), amount=r.randint(1, 9)) for _ in range(n)]
def discouraging(letter): return int(any(s in letter for s in COLD))
