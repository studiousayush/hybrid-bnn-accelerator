#!/usr/bin/env python3
"""Create deterministic small parameters and an input for RTL smoke verification."""
from pathlib import Path
import random
from fixed_reference import write_hex, load_params, infer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sim" / "fixtures"
rng = random.Random(20261225)
write_hex(OUT / "conv1_w.hex", [rng.randint(-240, 240) for _ in range(32 * 9)], 24)
write_hex(OUT / "conv1_b.hex", [rng.randint(-300, 500) for _ in range(32)], 24)
for layer, outc, inc in ((2, 32, 32), (3, 64, 32), (4, 64, 64)):
    write_hex(OUT / f"conv{layer}_sign.hex", [rng.randrange(2) for _ in range(outc * inc * 9)], 1)
    write_hex(OUT / f"conv{layer}_coeff.hex", [rng.choice((1024, 2048, 3072, 4096)) for _ in range(outc)], 24)
    write_hex(OUT / f"conv{layer}_bias.hex", [rng.randint(-1400, 1400) for _ in range(outc)], 24)
write_hex(OUT / "fc_w.hex", [rng.randint(-360, 360) for _ in range(7 * 64)], 16)
write_hex(OUT / "fc_b.hex", [rng.randint(-1200, 1200) for _ in range(7)], 16)
params = load_params(OUT)
for width, stem in ((8, "input"), (9, "input_8x9")):
    input_q = [[rng.randint(-4096, 4096) for _ in range(width)] for _ in range(8)]
    write_hex(OUT / f"{stem}.hex", input_q, 16)
    logits = infer(input_q, params)
    expected_name = "expected_logits.hex" if width == 8 else "expected_logits_8x9.hex"
    write_hex(OUT / expected_name, logits, 16)
    class_name = "expected_class.txt" if width == 8 else "expected_class_8x9.txt"
    (OUT / class_name).write_text(f"{max(range(7), key=logits.__getitem__)}\n")
    print(f"fixture {stem} logits:", logits)
