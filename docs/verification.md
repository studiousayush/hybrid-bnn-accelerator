# Verification record

## Scope

The verification checks RTL semantics against an independent integer-only Python reference, not against the absent trained model. It covers the full sequence Conv1 through FC at a reduced 8×9 geometry, including same padding, odd-width pooling, BN-folded coefficients, binary sign handling, GAP, FC logits, class selection, and the synchronous RAM utility.

## Procedure

1. `tools/make_fixture.py` deterministically writes fixed-point coefficients, binary sign bits, input values, and independent expected logits.
2. `tools/fixed_reference.py` evaluates every stage with Python integer arithmetic and the documented Q12 rounding/saturation rules.
3. `sim/tb_bnn_accel_top.sv` streams the input to RTL, starts inference, waits for `done`, and compares all seven signed logits and the predicted class.
4. `sim/tb_memories.sv` writes and synchronously reads a non-power-of-two depth RAM.

Run both checks with `./sim/run_tests.sh`.

## Observed result

```text
PASS: synchronous RAM write/read
RTL logits Q12: 395 -2615 94 776 -1148 315 -135
PASS: full fixed-point inference agrees with Python reference (7496 cycles)
```

The 8×9 test forces pooling to discard the last column, matching floor-mode max-pool output dimensions. The reference fixture generator and RTL run use the same parameter files, while expected values are calculated by a separate implementation rather than copied from RTL outputs.

## What is not verified

- Production checkpoint import and model-vs-RTL accuracy, because no `.pth` checkpoint or source dataset was provided.
- Full 64×401 simulation, synthesis, timing closure, FPGA resource use, or power. The small geometry validates functional behavior; the documented full-size numbers are analytical estimates.
- Formal properties, reset during an active inference, or input writes while busy beyond the documented ignore behavior.
- Portability across FPGA synthesis tools. Icarus Verilog 12.0 was used for simulation; no FPGA synthesis tool/target was present.
