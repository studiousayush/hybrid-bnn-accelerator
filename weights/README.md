# Production model weights

This directory is intentionally free of trained checkpoint files because none were present in the supplied folder. Export the notebook's trained `.pth` checkpoint and one already-preprocessed sample with:

```sh
python3 tools/export_checkpoint.py CHECKPOINT.pth SAMPLE.npy --out weights/model
```

The resulting `.hex` files are consumed by the `bnn_accel_top` file parameters. See the root README for tensor shapes, fixed-point encoding, and how to stream the generated input to the top-level interface. Generated model files are ignored by Git to avoid committing private data or large artifacts.
