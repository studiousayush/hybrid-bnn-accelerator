#!/usr/bin/env python3
"""Fold BN and export a notebook HybridBNN checkpoint as RTL Q12 memory files."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

FRAC = 12


def round_away(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5)).astype(np.int64)


def quantize(x: np.ndarray, bits: int) -> tuple[np.ndarray, int]:
    q = round_away(x * (1 << FRAC))
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    clipped = int(np.count_nonzero((q < lo) | (q > hi)))
    return np.clip(q, lo, hi), clipped


def write_hex(path: Path, values: np.ndarray, bits: int) -> None:
    mask = (1 << bits) - 1
    width = bits // 4
    path.write_text("".join(f"{int(v) & mask:0{width}x}\n" for v in np.asarray(values).reshape(-1)))


def fold_bn(weight: np.ndarray, bias: np.ndarray | None, state, prefix: str):
    gamma = state[f"{prefix}.weight"].detach().cpu().numpy().astype(np.float64)
    beta = state[f"{prefix}.bias"].detach().cpu().numpy().astype(np.float64)
    mean = state[f"{prefix}.running_mean"].detach().cpu().numpy().astype(np.float64)
    var = state[f"{prefix}.running_var"].detach().cpu().numpy().astype(np.float64)
    eps = 1e-5
    scale = gamma / np.sqrt(var + eps)
    shape = (len(scale),) + (1,) * (weight.ndim - 1)
    folded_w = weight * scale.reshape(shape)
    base_bias = np.zeros_like(mean) if bias is None else bias.astype(np.float64)
    folded_b = (base_bias - mean) * scale + beta
    return folded_w, folded_b, scale


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path, help="PyTorch state_dict from HybridBNN")
    ap.add_argument("sample_npy", type=Path, help="one already-preprocessed sample")
    ap.add_argument("--out", type=Path, default=Path("weights/model"))
    args = ap.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Install PyTorch to export a .pth checkpoint") from exc

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    state = checkpoint
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    saturation = {}

    w = state["conv1.weight"].detach().cpu().numpy().astype(np.float64)
    b = state["conv1.bias"].detach().cpu().numpy().astype(np.float64)
    fw, fb, _ = fold_bn(w, b, state, "bn1")
    q, saturation["conv1_weight"] = quantize(fw, 24); write_hex(out / "conv1_w.hex", q, 24)
    q, saturation["conv1_bias"] = quantize(fb, 24); write_hex(out / "conv1_b.hex", q, 24)

    for layer in (2, 3, 4):
        raw = state[f"conv{layer}.weight"].detach().cpu().numpy().astype(np.float64)
        alpha = np.mean(np.abs(raw), axis=(1, 2, 3))
        bn_prefix = f"bn{layer}"
        _, folded_b, bn_scale = fold_bn(raw, None, state, bn_prefix)
        # The convolution computes sum(input * sign(weight)); its scale is alpha*BN scale.
        signs = (raw >= 0).astype(np.uint8)  # explicit hardware convention for exact-zero weights
        write_hex(out / f"conv{layer}_sign.hex", signs, 1)
        coeff, saturation[f"conv{layer}_coeff"] = quantize(alpha * bn_scale, 24)
        bias, saturation[f"conv{layer}_bias"] = quantize(folded_b, 24)
        write_hex(out / f"conv{layer}_coeff.hex", coeff, 24)
        write_hex(out / f"conv{layer}_bias.hex", bias, 24)

    fcw = state["fc.weight"].detach().cpu().numpy().astype(np.float64)
    fcb = state["fc.bias"].detach().cpu().numpy().astype(np.float64)
    q, saturation["fc_weight"] = quantize(fcw, 16); write_hex(out / "fc_w.hex", q, 16)
    q, saturation["fc_bias"] = quantize(fcb, 16); write_hex(out / "fc_b.hex", q, 16)

    image = np.asarray(np.load(args.sample_npy)).squeeze()
    if image.ndim != 2:
        raise SystemExit(f"sample must squeeze to [height,width], got {image.shape}")
    iq, saturation["input"] = quantize(image, 16)
    write_hex(out / "input.hex", iq, 16)
    metadata = {
        "height": int(image.shape[0]), "width": int(image.shape[1]),
        "fractional_bits": FRAC, "rounding": "nearest, ties away from zero",
        "saturation_count_by_tensor": saturation,
        "files": sorted(p.name for p in out.glob("*.hex")),
    }
    (out / "export_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
