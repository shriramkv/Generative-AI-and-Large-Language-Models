# Section 3.1: a small preprocessing pipeline, and why it needs care with Indian languages
import re
import unicodedata

STOP = {"the", "is", "a", "an", "and", "of", "to", "in", "near", "it", "was"}

def tokenise(text):
    text = unicodedata.normalize("NFC", text)       # one spelling per character
    return re.findall(r"[^\W_]+|[^\w\s]", text.lower())

def stem(word):                                     # a deliberately crude stemmer
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word

ticket = "The pump is leaking oil. Leaks were noticed near the valves!"
tokens = tokenise(ticket)
print(tokens)
content = [t for t in tokens if t.isalpha() and t not in STOP]
print(content)
print([stem(t) for t in content])
print([stem(t) for t in ("bearing", "during", "pumps", "running")])   # stemming can hurt

# The same pattern on Hindi and Tamil
for sentence in ("हमारे घर में पानी नहीं है", "தமிழ் மொழி"):
    words = len(sentence.split())
    broken = re.findall(r"\w+", sentence)
    fixed = re.findall(r"[\w\u0900-\u0963\u0966-\u0D7F]+", sentence)   # add Indic vowel signs
    print(f"{words} words; plain \\w+ finds {len(broken)}: {broken}; Indic-aware finds {len(fixed)}")

# Two spellings that look identical on screen
a, b = "caf\u00e9", "cafe\u0301"
print(a == b, unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b))
