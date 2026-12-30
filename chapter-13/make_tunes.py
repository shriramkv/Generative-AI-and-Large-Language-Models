"""Section 13.4: collects fiddle tunes from Ryan's Mammoth Collection (Boston, 1883), which is out of copyright. The encoding comes with the music21 toolkit.
Keeps tunes in 2/4 and 4/4 time, moves each one to C (or A minor) and writes one symbol for every sixteenth note: a pitch, "-" for hold, or "." for silence.
    pip install music21 && python make_tunes.py          # under a minute; writes tunes.json"""
import json
from music21 import converter, corpus, interval, pitch
tunes, skipped = [], 0
for path in sorted(p for p in corpus.getPaths() if "ryansMammoth" in str(p)):
    try:
        s = converter.parse(path); ts = {t.ratioString for t in s.recurse().getElementsByClass("TimeSignature")}; k = next(iter(s.recurse().getElementsByClass("Key")), None)
        if not ts or not ts <= {"2/4", "4/4", "2/2"} or k is None: skipped += 1; continue
        shift = interval.Interval(k.tonic, pitch.Pitch("A" if k.mode == "minor" else "C")).semitones % 12; shift -= 12 if shift > 6 else 0
        row, name = [], s.metadata.title
        for n in s.parts[0].flatten().notesAndRests:
            if n.duration.isGrace: continue
            d = float(n.quarterLength) * 4
            if d != int(d) or d < 1: raise ValueError("a note that does not fit the grid")
            row += [str(n.pitch.midi + shift) if n.isNote else "."] + ["-" if n.isNote else "."] * (int(d) - 1)
        if len(row) >= 128: tunes.append({"title": name, "path": path.name if hasattr(path, "name") else str(path), "bar": 8 if "2/4" in ts else 16, "steps": row})
        else: skipped += 1
    except Exception: skipped += 1
json.dump(tunes, open("tunes.json", "w")); print(len(tunes), "tunes kept,", skipped, "left out;", sum(len(t["steps"]) for t in tunes), "sixteenth notes")
