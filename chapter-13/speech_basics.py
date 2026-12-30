"""Section 13.3: a mel spectrogram from scratch, word error rate, and what noise does to a recogniser.
    python speech_basics.py                       # numpy only
    pip install pocketsphinx                      # a small, old recogniser whose English model comes with the package
    python speech_basics.py --recognise           # word error rate at several noise levels (about a minute)"""
import json, re, sys, unicodedata, wave
import numpy as np
def read(path):
    with wave.open(path) as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768; x = x.reshape(-1, w.getnchannels()).mean(1); return x, w.getframerate()
def mel(f): return 2595 * np.log10(1 + f / 700)
def mel_spectrogram(x, sr, bands=80, window=0.025, hop=0.010):
    """Cut the sound into overlapping windows, measure the energy at each frequency, and collect it in bands that are narrow for low and wide for high notes."""
    n, h = int(sr * window), int(sr * hop); size = 1024; frames = np.stack([x[i:i + n] * np.hanning(n) for i in range(0, len(x) - n, h)])
    power = abs(np.fft.rfft(frames, size)) ** 2; edges = 700 * (10 ** (np.linspace(0, mel(sr / 2), bands + 2) / 2595) - 1); f = np.fft.rfftfreq(size, 1 / sr)
    bank = np.stack([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None) for a, b, c in zip(edges, edges[1:], edges[2:])])
    return np.log10(np.maximum(power @ bank.T, 1e-10))
def words(s):                                                      # keep letters, vowel signs and digits of any script
    return "".join(c if unicodedata.category(c)[0] in "LMN" or c == "'" else " " for c in unicodedata.normalize("NFC", s.lower())).split()
def wer(truth, heard):
    """Word error rate and its parts: substitutions, deletions, insertions."""
    a, b = words(truth), words(heard); D = [[(j, 0, 0, j) for j in range(len(b) + 1)]] + [[(i, 0, i, 0)] for i in range(1, len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            s, d, n = D[i - 1][j - 1], D[i - 1][j], D[i][j - 1]; same = a[i - 1] == b[j - 1]
            D[i].append(min((s[0] + (not same), s[1] + (not same), s[2], s[3]), (d[0] + 1, d[1], d[2] + 1, d[3]), (n[0] + 1, n[1], n[2], n[3] + 1)))
    e, s, d, n = D[-1][-1]; return dict(wer=e / len(a), sub=s, dele=d, ins=n, words=len(a))
if __name__ == "__main__":
    T, H = "Replace both belts on AHU 3 and set the tension to 45 newtons", "Replace both belts on AHU 3 and set tension to 25 newtons please"
    print("example", wer(T, H)); print("Tamil  ", wer("லிஃப்ட் மோட்டாருக்கு பவர் வரல", "லிப்ட் மோட்டாருக்கு பவர் வரல"))
    x, sr = read("samples/voice_note.wav"); M = mel_spectrogram(x, sr); print(f"voice note: {len(x) / sr:.1f} s at {sr} Hz = {len(x):,} samples -> spectrogram {M.shape[0]} x {M.shape[1]} = {M.size:,} numbers")
    if "--recognise" in sys.argv:
        from pocketsphinx import Decoder
        truth = open("samples/voice_note.txt").read(); y = np.interp(np.arange(0, len(x) / sr, 1 / 16000), np.arange(len(x)) / sr, x); r = np.random.default_rng(0); out = {}
        for snr in (None, 20, 10, 5, 0):
            z = y if snr is None else y + r.normal(0, np.sqrt((y ** 2).mean() / 10 ** (snr / 10)), len(y)); z = np.clip(z / abs(z).max() * 0.9, -1, 1)
            d = Decoder(samprate=16000); d.start_utt(); d.process_raw((z * 32767).astype("<i2").tobytes(), full_utt=True); d.end_utt(); h = d.hyp().hypstr if d.hyp() else ""
            out[str(snr)] = wer(truth, h); print(f"noise {'none' if snr is None else str(snr) + ' dB':6s} WER {out[str(snr)]['wer']:.0%}  ", h[:200])
        json.dump(out, open("speech_basics.json", "w"))
