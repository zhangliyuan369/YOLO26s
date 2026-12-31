# PyTorch CUDA near-field simulator

This module ports the repository's scalar paraxial Fresnel near-field model to PyTorch. It keeps coherent complex fields, multiple thin-screen planes, observation-plane dark spots, correlated background texture, detector pixel integration, shot/read noise, 8-bit previews, 16-bit masters and YOLO-format labels.

The renderer uses the same main assumptions as the MATLAB model in `nearfield_model/`.
The ring label extent is a Fresnel-support estimate. It must be calibrated against measured images before a benchmark result is reported.

## Install

```bash
python -m pip install -r pytorch_nearfield/requirements.txt
```

Use a CUDA-enabled PyTorch build for GPU generation. The renderer falls back to CPU when `--device cuda` is requested without CUDA.

## Smoke test

```bash
python -m pytorch_nearfield.generate_dataset \
  --output runs/pytorch_smoke \
  --scenes 4 --size 512 --samples-per-pixel 1 --guard-pixels 64 \
  --density D3 --style mixed --device cuda
python -m pytorch_nearfield.validate_dataset runs/pytorch_smoke
```

## Production example

```bash
python -m pytorch_nearfield.generate_dataset \
  --output runs/pytorch_dense_v1 \
  --scenes 100 --size 2048 --samples-per-pixel 2 --guard-pixels 256 \
  --density D5 --style crowded --device cuda
```

The output contains 8-bit YOLO images, 16-bit image masters, labels, per-scene JSON metadata, `manifest.json`, `manifest.csv`, and `data.yaml`.

## MATLAB parity checks

For a fixed seed and identical physical parameters, compare the MATLAB and PyTorch versions using:

- relative L2 error of noiseless intensity
- total integrated energy error
- ring support diameter error
- dark-spot center error
- camera noise mean and standard deviation

The PyTorch implementation should be treated as equivalent only after these checks pass on a small golden set.

## Full density-stratified dataset

The complete MATLAB-style split distribution is available from the final entry point:

```bash
python -m pytorch_nearfield.generate_final_dataset \
  --output runs/pytorch_final_v1 --size 2048 \
  --samples-per-pixel 2 --guard-pixels 256 --device cuda
```

For a smoke run, limit both the number of distribution groups and scenes per group:

```bash
python -m pytorch_nearfield.generate_final_dataset \
  --output runs/pytorch_final_smoke --limit-groups 2 \
  --limit-per-group 1 --size 512 --samples-per-pixel 1 \
  --guard-pixels 64 --device cpu
```
