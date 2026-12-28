# Downloads the two public-domain corpora used in this chapter (about 5.5 MB in total)
import io, pathlib, urllib.request, zipfile

SHAKESPEARE = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
GUTENBERG = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/gutenberg.zip"

if not pathlib.Path("input.txt").exists():
    urllib.request.urlretrieve(SHAKESPEARE, "input.txt")
if not pathlib.Path("gutenberg.txt").exists():
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(GUTENBERG).read()))
    names = sorted(n for n in archive.namelist() if n.endswith(".txt"))
    text = "\n".join(archive.read(n).decode("latin-1") for n in names)
    pathlib.Path("gutenberg.txt").write_text(text, encoding="utf-8")
for name in ("input.txt", "gutenberg.txt"):
    print(name, f"{len(pathlib.Path(name).read_text(encoding='utf-8').split()):,} words")
