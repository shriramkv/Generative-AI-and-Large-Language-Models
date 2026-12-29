"""Section 6.1, Table 6.2: the same legal text in English and nine Indian languages, through three tokenisers.
Text: Articles 1 to 30 of the Universal Declaration of Human Rights (United Nations), from the NLTK udhr2 corpus.
Needs: pip install tiktoken, and internet on the first run."""
import io, urllib.request, zipfile
import tiktoken

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/udhr2.zip"
START = {"eng": ("English", "Article 1"), "hin": ("Hindi", "अनुच्छेद १."), "mar": ("Marathi", "कलम १ :"),
         "ben": ("Bengali", "ধারা ১"), "guj": ("Gujarati", "અનુચ્છેદ ૧:"), "pan": ("Punjabi", "ਆਰਟੀਕਲ: 1"),
         "urd": ("Urdu", "دفعہ ۱"), "tam": ("Tamil", "உறுப்புரை 1"), "kan": ("Kannada", "ನಿಬಂಧನೆ  ೧."),
         "mal": ("Malayalam", "വകുപ്പ്\u200c 1.")}
archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
texts = {}
for code, (name, marker) in START.items():
    lines = [l.strip() for l in archive.read(f"udhr2/{code}.txt").decode("utf-8").splitlines()]
    first = next(i for i, l in enumerate(lines) if l.startswith(marker))      # skip title and preamble
    texts[name] = "\n".join(l for l in lines[first:] if l)

encoders = [tiktoken.get_encoding(n) for n in ("gpt2", "cl100k_base", "o200k_base")]
base = [len(e.encode(texts["English"])) for e in encoders]
print(f"{'':10s} characters   bytes |   gpt2  ratio | cl100k  ratio | o200k  ratio")
for name, text in texts.items():
    n = [len(e.encode(text)) for e in encoders]
    print(f"{name:10s} {len(text):10,d} {len(text.encode('utf-8')):7,d} | "
          + " | ".join(f"{k:6,d}  {k / b:5.2f}" for k, b in zip(n, base)))
