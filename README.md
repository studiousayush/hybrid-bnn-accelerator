# Hybrid BNN Accelerator

A fixed-point RTL inference baseline and verification flow for the wildlife audio HybridBNN in the supplied training notebook. The project includes a synthesizable SystemVerilog top, a PyTorch checkpoint exporter, an independent integer reference, deterministic simulation vectors, and a record of notebook defects.

The original notebook reports training, but the folder did not include its `.pth` checkpoint, training/test `.npy` data, or any exported model parameters. The RTL is therefore verified against the included deterministic fixture, not against the trained wildlife model. Use `tools/export_checkpoint.py` with the actual checkpoint and one preprocessed sample to create production parameter files.

## Start here

This repo turns one audio feature image into one of seven wildlife sound classes. The model first finds patterns in the input, then gives each class a score. The class with the highest score is the prediction.

A few terms used below:

| Term | Plain-language meaning |
| --- | --- |
| BNN | A neural network that stores many convolution weights as either +1 or -1 to reduce model storage and simplify math. |
| RTL | Verilog/SystemVerilog code that describes digital hardware. |
| Inference | Running the trained model to make a prediction. This repo covers inference, not model training. |
| Feature map | The values a convolution stage produces; each map highlights patterns it found. |
| Fixed point / Q12 | Numbers stored as integers with 12 fractional bits. For example, integer 4096 represents real number 1.0. |
| BN folding | Combining batch normalization into convolution weights and bias so the hardware does not need a separate BN block. |

### Project flow

```mermaid
flowchart LR
    A["Training notebook and checkpoint"] --> B["Checkpoint exporter<br/>fold BN and quantize"]
    C["Preprocessed sample"] --> B
    B --> D["Hex parameter and input files"]
    D --> E["RTL accelerator"]
    E --> F["Seven class scores and predicted class"]
    G["Independent integer reference"] --> H["Expected scores"]
    E --> I["RTL simulation"]
    H --> I
```

The checkpoint and sample are not included in this checkout. The included simulation fixture gives the RTL a small deterministic input and parameter set so the whole data path can still be checked.

### Neural-network block diagram

```mermaid
flowchart LR
    A["Input feature image<br/>1 × 64 × 401"] --> B["Conv1<br/>3×3, 32 maps<br/>ordinary weights + BN + ReLU"]
    B --> C["Conv2<br/>3×3, 32 maps<br/>binary weights + BN + sign"]
    C --> D["Max pool 2×2"]
    D --> E["Conv3<br/>3×3, 64 maps<br/>binary weights + BN + sign"]
    E --> F["Conv4<br/>3×3, 64 maps<br/>binary weights + BN + sign"]
    F --> G["Max pool 2×2"]
    G --> H["Global average<br/>one value per map"]
    H --> J["Fully connected<br/>64 inputs → 7 scores"]
    J --> K["Predicted class<br/>highest score"]
```

Each convolution looks at a 3×3 neighborhood. The first layer keeps ordinary learned weights. The next three layers use +1/-1 weights. Pooling reduces the image size, and global average pooling turns each of the final 64 maps into one number for the seven-class output layer.

### Hardware interface block diagram

```mermaid
flowchart TB
    HOST["Testbench or host"] -->|"in_we, in_addr, in_data"| IMEM["Input memory<br/>inside bnn_accel_top"]
    HOST -->|"start"| CTRL["Controller / state machine"]
    IMEM --> C1["Conv1 datapath"]
    C1 --> C2["Conv2 datapath"]
    C2 --> P1["Pool1"]
    P1 --> C3["Conv3 datapath"]
    C3 --> C4["Conv4 datapath"]
    C4 --> P2["Pool2"]
    P2 --> GAP["Global average"]
    GAP --> FC["7-class output layer"]
    CTRL -. "coordinates stages" .-> C1
    CTRL -.-> C2
    CTRL -.-> P1
    CTRL -.-> C3
    CTRL -.-> C4
    CTRL -.-> P2
    CTRL -.-> GAP
    CTRL -.-> FC
    FC -->|"logit0…logit6, predicted_class"| HOST
    CTRL -->|"busy, done"| HOST
```

To use the RTL, write one signed Q12 input value per clock at consecutive row-major addresses, pulse `start`, then wait until `done` is high. `busy` shows that inference is still running. The seven `logit` outputs are class scores; `predicted_class` is the index of the largest score.

### Quick start

1. Run `./sim/run_tests.sh` to check the RTL and memory utilities.
2. Read [Network and numeric contract](#network-and-numeric-contract) for tensor sizes and number formats.
3. If you have the trained `.pth` checkpoint and a preprocessed sample, follow [Export actual trained parameters](#export-actual-trained-parameters).
4. Use the [notebook audit](docs/notebook_audit.md) to understand which original training and verification results should not be trusted.

## Contents

- [Repository layout](#repository-layout)
- [Network and numeric contract](#network-and-numeric-contract)
- [Run the verification](#run-the-verification)
- [Export actual trained parameters](#export-actual-trained-parameters)
- [Design size and throughput estimates](#design-size-and-throughput-estimates)
- [Current limitations](#current-limitations)
- [Notebook and source bugs found](#notebook-and-source-bugs-found)

## Repository layout

```text
rtl/                 RTL accelerator and synchronous memory modules
sim/                 Icarus Verilog testbenches and run script
sim/fixtures/        Small deterministic parameters, input, and expected logits
tools/               PyTorch exporter, integer reference, fixture generator
docs/                Derivations, interface notes, and verification record
weights/             Place for generated production weights (not in this checkout)
research/             Original notebook and the three originally supplied Verilog files
```

## Network and numeric contract

The observed training tensor is `NCHW = [N, 1, 64, 401]`. The notebook also uses a 64×400 dummy tensor, but its training tensors and the original `input_buffer` depth (25,664) indicate width 401. This project defaults to 64×401 and keeps height and width as top-level parameters.

| Stage | Input | Operation | Output |
| --- | --- | --- | --- |
| Conv1 | 1×64×401 | 3×3, same pad, 32 channels, BN folded, ReLU | 32×64×401 |
| Conv2 | 32×64×401 | 3×3, same pad, binary weights, BN folded, sign | 32×64×401 |
| Pool1 | 32×64×401 | 2×2 max pool, stride 2, floor dimensions | 32×32×200 |
| Conv3 | 32×32×200 | 3×3, same pad, binary weights, BN folded, sign | 64×32×200 |
| Conv4 | 64×32×200 | 3×3, same pad, binary weights, BN folded, sign | 64×32×200 |
| Pool2 | 64×32×200 | 2×2 max pool, stride 2 | 64×16×100 |
| GAP | 64×16×100 | average 1,600 cells per channel | 64 |
| FC | 64 | 64→7 linear classifier, dropout disabled for inference | 7 logits |

The datapath uses signed 16-bit values with 12 fractional bits, range `[-8, 7.999755859375]`. The notebook calls this Q4.12; the explicit width and fraction count are used here to avoid Q-format naming ambiguity. Folded convolution coefficients are stored as signed 24-bit Q12 to leave headroom for BN scale. FC weights and biases are signed 16-bit Q12.

Every product is accumulated at 64-bit width in the reference RTL. Q24 convolution/classifier results are rounded to nearest with ties away from zero, shifted right by 12, and saturated to signed 16-bit. ReLU is applied after Conv1. Activation sign returns -1, 0, or +1; max pool uses signed numeric comparison. Binary weight files contain one bit per weight, where 1 means +1 and 0 means -1. An exactly zero trained weight is exported as +1 by an explicit convention.

Batch normalization is folded into convolution parameters:

```text
s[o]       = gamma[o] / sqrt(running_var[o] + eps)
W_fold[o]  = W[o] * s[o]
b_fold[o]  = (b[o] - running_mean[o]) * s[o] + beta[o]
```

For binary layers, `alpha[o] = mean(abs(W[o]))` and the stored multiplier is `alpha[o] * s[o]`; the RTL sums input values with ± signs and multiplies that sum by this folded coefficient. Dropout has no inference effect and is omitted.

## Run the verification

This check compiles the hardware, runs it on the small included sample, and compares its seven scores with the independent Python calculation. It finishes in a few seconds on a typical development machine.

Requirements for the RTL smoke test are Python 3 and Icarus Verilog (`iverilog`, `vvp`). The Python reference and fixture generator use only the standard library.

```sh
./sim/run_tests.sh
```

The checked-in run uses an 8×9 input to exercise odd-width pooling and all four convolution layers. Expected final Q12 logits are independently generated by `tools/fixed_reference.py`:

```text
395 -2615 94 776 -1148 315 -135
```

The class is 3. The test also checks the synchronous simple-dual-port RAM. The top-level logit vectors match the integer reference exactly. This is functional simulation only; it is not a timing, FPGA resource, formal, or trained-model accuracy result.

To regenerate the fixture and run the top-level reference manually:

```sh
python3 tools/make_fixture.py
python3 tools/fixed_reference.py --params sim/fixtures \
  --input sim/fixtures/input_8x9.hex --height 8 --width 9
```

## Export actual trained parameters

Install PyTorch and NumPy in an environment that can load the notebook's checkpoint, then run:

```sh
python3 tools/export_checkpoint.py best_hybrid_bnn.pth one_preprocessed_sample.npy \
  --out weights/model
```

The `.npy` sample must already have the same preprocessing as notebook `X_test` and squeeze to `[height, width]`; the default model dimensions should be 64×401. The exporter folds BN, quantizes all tensors, writes the Q12 input and weight memories, and records how many values saturated in `weights/model/export_metadata.json`.

Pass those file paths to the `bnn_accel_top` parameters. The top accepts the input as row-major signed Q12 words: hold `in_we=1` for one clock per sample value at addresses `0..height*width-1`, deassert it, then pulse `start`. Wait for `done`; `busy` is high during inference. Read `predicted_class` and `logit0` through `logit6`. Input writes while `busy` is high are ignored.

Without parameter file paths, the top initializes weights and biases to zero. That makes elaboration and interface bring-up easy, but it does not represent a trained network.

## Design size and throughput estimates

For the default 64×401 input:

- Trainable notebook parameters: 65,671 (including unfused BN parameters).
- Exported folded values: 65,607 (conv1 BN is absorbed into its weights and biases).
- Exported parameter storage: about 87,152 bits (10.64 KiB) at the documented widths, before file/header overhead.
- Convolution MAC-equivalents: 597,805,056; FC adds 448 products. Binary layers can replace sign multiplications with additions/subtractions or XNOR/popcount where the input representation permits it.
- Feature storage in this reference top: 2,794,624 16-bit words, about 5.33 MiB, including input, intermediate maps, and GAP values.
- Inference loop: about 2,768,967 compute clocks, plus 25,664 clocks to load one sample, excluding control gaps.

The RTL retires one output element per clock while reducing all channels and the 3×3 kernel in combinational logic. This is a functional reference architecture, not a resource/timing-optimized FPGA implementation: the large feature arrays and wide reduction logic need a target-specific memory/parallelism plan. A practical implementation should use external memory or line buffers, tune the number of parallel output channels/MAC lanes, and synthesize against a named FPGA and clock target before claiming fit or latency.

Detailed arithmetic and resource calculations are in [docs/design_calculations.md](docs/design_calculations.md). Notebook defects and their impact are listed in [docs/notebook_audit.md](docs/notebook_audit.md). Verification evidence and limitations are in [docs/verification.md](docs/verification.md).

## Current limitations

- No source checkpoint or dataset was present, so no production weight export or comparison to notebook validation accuracy could be run.
- The reported 5-fold accuracy values in the notebook are not reliable because the fold loaders and training state are reused incorrectly; see the audit.
- There is no target FPGA, clock target, or external-memory interface specification, so PPA and deployment sizing remain open.
- Only the functional fixed-point path and the included synchronous RAM have been simulated here. The legacy `input_buffer` is retained as a cleaned utility but is not instantiated by the top-level reference.

## Notebook and source bugs found

- The 5-fold code reuses the last fold's loaders, model, and optimizer across folds, and appends one accuracy after all folds. Its later hard-coded 89.21% summary is not a valid verified cross-validation result.
- The debug trace binarizes after Conv1 although the model binarizes after Conv2. Several staged verifier cells redefine the same function and refer to undefined intermediate variables.
- The notebook exports Conv1/FC as scaled int8 while its later fixed-point helpers use 16-bit Q12. Its saved intermediate tensors are quantized only after float inference, so they are not stage-by-stage fixed-point golden outputs.
- Width 400 dummy tensors conflict with the observed 401-column training tensors and the original 25,664-word input buffer.
- The supplied `tb_hybrid_bnn_top.v` was a 102-byte whitespace-only file. No trained checkpoint or dataset files were present.

The full source-level audit and impact are in [docs/notebook_audit.md](docs/notebook_audit.md).
