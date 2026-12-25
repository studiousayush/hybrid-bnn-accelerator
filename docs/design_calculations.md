# Design calculations and methodology

## Tensor dimensions

The notebook's training arrays are printed as `[N, 1, 64, 401]`, and its original input buffer depth is `64×401 = 25,664` samples. The 64×400 value appears only in dummy examples. The design defaults to the observed 401 columns.

Same-padded 3×3 convolutions preserve dimensions. Max pooling uses kernel and stride 2 with floor output dimensions:

```text
64 × 401 → 64 × 401 → 32 × 200 → 32 × 200 → 16 × 100
```

Pooling drops the final odd column at the first pool. GAP therefore averages `16×100 = 1,600` values per channel.

## Parameter count

| Layer | Weight count | Bias/normalization values as trained | Trained parameter count |
| --- | ---: | ---: | ---: |
| Conv1 + BN1 | 32×1×3×3 = 288 | Conv bias 32 + BN gamma/beta 64 | 384 |
| Conv2 + BN2 | 32×32×3×3 = 9,216 | BN gamma/beta 64 | 9,280 |
| Conv3 + BN3 | 64×32×3×3 = 18,432 | BN gamma/beta 128 | 18,560 |
| Conv4 + BN4 | 64×64×3×3 = 36,864 | BN gamma/beta 128 | 36,992 |
| FC | 7×64 = 448 | FC bias 7 | 455 |
| **Total** |  |  | **65,671** |

The notebook's `sum(p.numel())` output of 65,671 is consistent with this architecture. BN folding removes Conv1's 64 standalone gamma/beta entries and incorporates them in 288 folded weights and 32 folded biases. Binary-layer weight count is unchanged; their BN values become one folded multiplier and one folded bias per output channel. The exported data represents 65,607 values.

## Fixed-point calculations

Use `F=12` fractional bits. For signed input `x_q` and folded Conv1 coefficient `w_q`, both Q12:

```text
acc_q24 = sum(x_q * w_q) + (bias_q12 << 12)
y_q12   = saturate16(round_away_from_zero(acc_q24 / 2^12))
```

For binary convolution, weight signs are `s ∈ {-1,+1}` and the coefficient already contains the binary scaling factor and BN scale:

```text
dot_q12 = sum(input_q12 * s)
acc_q24 = dot_q12 * coeff_q12 + (folded_bias_q12 << 12)
y_q12   = saturate16(round_away_from_zero(acc_q24 / 2^12))
```

Activation sign converts `y_q12` to `-4096`, `0`, or `+4096`. For each FC class, the 64 Q12 GAP values multiply 64 Q12 FC weights and accumulate with the Q12 bias shifted by 12. GAP divides the signed sum by 1,600 using nearest rounding with ties away from zero. Convolution padding inserts zero; it does not wrap or clamp coordinates.

The signed 16-bit value range is `[-32768,32767]`, equivalent to real values `[-8, 7.999755859375]`. A 24-bit Q12 folded coefficient has range `[-2048, 2047.999755859375]`. Exporter saturation counts must be reviewed; saturation in weights or biases can materially alter predictions.

## Compute count

Counting one multiply/add per receptive-field term, with same padding still producing a complete output grid:

```text
Conv1 = 64×401×32×1×3×3     =   7,391,232
Conv2 = 64×401×32×32×3×3   = 236,519,424
Conv3 = 32×200×64×32×3×3   = 117,964,800
Conv4 = 32×200×64×64×3×3  = 235,929,600
FC    = 7×64               =         448
Total                         597,805,504 MAC-equivalents
```

A binary weight layer can perform signed accumulation instead of general multipliers. Conv2 still consumes full-precision Conv1 activations, so it is an add/subtract reduction rather than pure XNOR/popcount. Conv3/Conv4 operate on ternary sign activations; they can use a specialized binary/ternary datapath if zero handling is preserved.

## Memory and cycle estimate

Full feature storage in `bnn_accel_top` is:

```text
input   1×64×401       25,664 words
fmap1   32×64×401     821,248 words
fmap2   32×64×401     821,248 words
pool1   32×32×200     204,800 words
fmap3   64×32×200     409,600 words
fmap4   64×32×200     409,600 words
pool2   64×16×100     102,400 words
GAP     64                   64 words
Total                  2,794,624 words × 16 bits = 44,713,984 bits ≈ 5.33 MiB
```

The output-loop cycle estimate adds the number of output words written by each stage: 821,248 + 821,248 + 204,800 + 409,600 + 409,600 + 102,400 + 64 + 7 = 2,768,967 clocks. Loading the input adds 25,664 clocks. This excludes transitions and assumes one output per clock. It is an algorithmic count, not a timing claim. The current architecture implements full channel/kernel reductions combinationally for each output; memory-port pressure and logic depth must be addressed for a selected FPGA.
