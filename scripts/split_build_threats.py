"""Build data/threat_frames (match-partitioned) for a seeded match set.

Usage: python scripts/split_build_threats.py [sample|validation]
sample     = random.Random(42).sample(match_dirs(), 10)        (Day-3 set)
validation = random.Random(1234).sample(remaining, 30)
"""
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dci.paths import match_dirs
from dci.threats import build_match_threats, write_match_partition

which = sys.argv[1] if len(sys.argv) > 1 else "sample"
matches = match_dirs()
sample = random.Random(42).sample(matches, 10)
remaining = [m for m in matches if m not in sample]
validation = random.Random(1234).sample(remaining, 30)
todo = sample if which == "sample" else validation

out = ROOT / "data" / "threat_frames"
for m in todo:
    t0 = time.time()
    th = build_match_threats(m)
    write_match_partition(th, out, m.name)
    print(m.name, len(th), int(th.relevant.sum()), f"{time.time()-t0:.1f}s", flush=True)
