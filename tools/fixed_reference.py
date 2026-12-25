#!/usr/bin/env python3
"""Integer-only reference for the RTL's signed Q12 inference datapath (stdlib only)."""
from __future__ import annotations
import argparse
from pathlib import Path

FRAC = 12
QMIN, QMAX = -32768, 32767


def read_hex(path: Path, count: int, bits: int, signed: bool = True) -> list[int]:
    vals = []
    mask = (1 << bits) - 1
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if line:
            value = int(line, 16) & mask
            if signed and value & (1 << (bits - 1)):
                value -= 1 << bits
            vals.append(value)
    if len(vals) != count:
        raise ValueError(f"{path}: expected {count} entries, found {len(vals)}")
    return vals


def write_hex(path: Path, values, bits: int) -> None:
    mask, width = (1 << bits) - 1, bits // 4
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{int(v) & mask:0{width}x}\n" for v in flatten(values)))


def flatten(values):
    if isinstance(values, (list, tuple)):
        for value in values:
            yield from flatten(value)
    else:
        yield values


def round_shift_q12(v: int) -> int:
    rounded = v + 2048 if v >= 0 else v - 2048
    return max(QMIN, min(QMAX, rounded >> FRAC))


def round_div_nearest_away(v: int, d: int) -> int:
    if v >= 0:
        return (v + d // 2) // d
    return -((-v + d // 2) // d)


def load_params(d: Path):
    p = {}
    p["c1w"] = read_hex(d / "conv1_w.hex", 32 * 9, 24)
    p["c1b"] = read_hex(d / "conv1_b.hex", 32, 24)
    for n, outc, inc in ((2, 32, 32), (3, 64, 32), (4, 64, 64)):
        p[f"s{n}"] = read_hex(d / f"conv{n}_sign.hex", outc * inc * 9, 1, signed=False)
        p[f"c{n}"] = read_hex(d / f"conv{n}_coeff.hex", outc, 24)
        p[f"b{n}"] = read_hex(d / f"conv{n}_bias.hex", outc, 24)
    p["fcw"] = read_hex(d / "fc_w.hex", 7 * 64, 16)
    p["fcb"] = read_hex(d / "fc_b.hex", 7, 16)
    return p


def conv1(inp, h: int, w: int, p):
    out = [[[0 for _ in range(w)] for _ in range(h)] for _ in range(32)]
    for oc in range(32):
        for y in range(h):
            for x in range(w):
                acc = p["c1b"][oc] << FRAC
                for ky in range(3):
                    for kx in range(3):
                        yy, xx = y + ky - 1, x + kx - 1
                        if 0 <= yy < h and 0 <= xx < w:
                            wi = oc * 9 + ky * 3 + kx
                            acc += inp[yy][xx] * p["c1w"][wi]
                out[oc][y][x] = max(0, round_shift_q12(acc))
    return out


def binconv(inp, h: int, w: int, p, layer: int):
    inc = len(inp)
    outc = (32, 64, 64)[layer - 2]
    signs, coeff, bias = p[f"s{layer}"], p[f"c{layer}"], p[f"b{layer}"]
    out = [[[0 for _ in range(w)] for _ in range(h)] for _ in range(outc)]
    for oc in range(outc):
        for y in range(h):
            for x in range(w):
                dot = 0
                for ic in range(inc):
                    for ky in range(3):
                        for kx in range(3):
                            yy, xx = y + ky - 1, x + kx - 1
                            if 0 <= yy < h and 0 <= xx < w:
                                wi = oc * inc * 9 + ic * 9 + ky * 3 + kx
                                val = inp[ic][yy][xx]
                                dot += val if signs[wi] else -val
                q = round_shift_q12(dot * coeff[oc] + (bias[oc] << FRAC))
                out[oc][y][x] = 4096 if q > 0 else (-4096 if q < 0 else 0)
    return out


def maxpool2(inp):
    ch, h, w = len(inp), len(inp[0]), len(inp[0][0])
    h2, w2 = h // 2, w // 2
    return [[[max(inp[c][2*y+dy][2*x+dx] for dy in range(2) for dx in range(2))
              for x in range(w2)] for y in range(h2)] for c in range(ch)]


def infer(input_q12, p):
    h, w = len(input_q12), len(input_q12[0])
    x = conv1(input_q12, h, w, p)
    x = binconv(x, h, w, p, 2)
    x = maxpool2(x)
    h, w = h // 2, w // 2
    x = binconv(x, h, w, p, 3)
    x = binconv(x, h, w, p, 4)
    x = maxpool2(x)
    h, w = h // 2, w // 2
    count = h * w
    gap = [round_div_nearest_away(sum(x[c][y][xx] for y in range(h) for xx in range(w)), count)
           for c in range(64)]
    logits = []
    for cls in range(7):
        acc = p["fcb"][cls] << FRAC
        for ch in range(64):
            acc += gap[ch] * p["fcw"][cls * 64 + ch]
        logits.append(round_shift_q12(acc))
    return logits


def run(params_dir: Path, input_file: Path, height: int, width: int):
    p = load_params(params_dir)
    vec = read_hex(input_file, height * width, 16)
    image = [vec[y * width:(y + 1) * width] for y in range(height)]
    return infer(image, p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--params", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--height", type=int, default=8)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--write-logits", type=Path)
    args = ap.parse_args()
    logits = run(args.params, args.input, args.height, args.width)
    print("logits_q12:", " ".join(str(v) for v in logits))
    print("prediction:", max(range(len(logits)), key=logits.__getitem__))
    if args.write_logits:
        write_hex(args.write_logits, logits, 16)


if __name__ == "__main__":
    main()
