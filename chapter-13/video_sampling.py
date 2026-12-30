"""Section 13.5: does it matter how many frames of a video you look at? Standard library only; seconds."""
import random
def chance(event, gap): return min(1.0, event / gap)                       # one frame every `gap` seconds, starting at a random moment
def simulate(event, gap, r=random.Random(0), n=100_000): return sum((-(r.random() * 1000) % gap) < event for _ in range(n)) / n
def tokens(minutes, gap, per_frame=258): return minutes * 60 / gap * per_frame
for e in (0.5, 2, 5):
    print(f"event of {e} s:", "  ".join(f"every {g:g} s {chance(e, g):.0%} (simulated {simulate(e, g):.0%})" for g in (0.5, 1, 5, 10)))
print("a 60-minute recording at 250 tokens a frame:", {g: f"{tokens(60, g, 250):,.0f}" for g in (0.5, 1, 5, 10)})
def two_stage(minutes, coarse, windows, length, fine, per_frame=250): return tokens(minutes, coarse, per_frame) + windows * length / fine * per_frame
print("coarse look every 10 s, then 5 windows of 20 s at 4 frames a second:", f"{two_stage(60, 10, 5, 20, .25):,.0f} tokens")
