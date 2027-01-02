# PyTorch CUDA near-field simulation

The repository now includes a PyTorch implementation under `pytorch_nearfield/`.
It mirrors the existing scalar paraxial Fresnel model while adding a CUDA-ready
renderer, dense D2-D9 scene generation, 8-bit previews, 16-bit masters, YOLO
labels, per-scene metadata, and dataset validation.

## Quick start

```bash
python -m pip install -r pytorch_nearfield/requirements.txt
python -m pytorch_nearfield.generate_dataset \
  --output runs/pytorch_smoke --scenes 4 --size 512 \
  --samples-per-pixel 1 --guard-pixels 64 --density D3 \
  --style mixed --device cuda --require-cuda
python -m pytorch_nearfield.validate_dataset runs/pytorch_smoke
```

Use a CUDA-enabled PyTorch build for GPU execution. Production commands pass
`--require-cuda`, so a CPU-only PyTorch installation fails before generating a
misleading CPU dataset.

## Production generation

```bash
python -m pytorch_nearfield.generate_dataset \
  --output runs/pytorch_dense_v1 --scenes 100 --size 2048 \
  --samples-per-pixel 2 --guard-pixels 256 --density D5 \
  --style crowded --device cuda --require-cuda
```

The Python renderer is validated against the MATLAB implementation on a fixed
golden set before using it for benchmark claims. Ring label extents are based on
a Fresnel support estimate and still require calibration against measured
near-field images.

The final profile is the half-size 400-parent-image split: 250 train, 50
validation, 50 standard test and 50 hard test. Use
`pytorch_nearfield.generate_final_dataset` with `--device cuda --require-cuda`.
The `--limit-groups` and `--limit-per-group` options provide a small smoke run
before a full GPU batch.
