# Compact near-field ring preview

Run `export_compact_nearfield` in MATLAB from this directory. The original
`export_sharp_nearfield.m` is preserved. The three functions in
`nearfield_model/` are unmodified copies of the original near-field model.

The new entry point retains the 2048 x 2048 output, 4 um sampling, 8.192 mm
field, 351 nm wavelength, multi-plane coherent propagation, observation-plane
dark patches, weak spots, and scratch. The upstream defect distances are
multiplied by 0.02 (6, 12, 18 mm), and their radii by 0.28 (22.4--42 um).
Centers and physical screen edge widths are preserved. The background is
generated at the same resolution and seed as the previous 2048-pixel scene.
There is no image rescaling, sharpening, local contrast enhancement, or global
blur applied to the full image. This preview disables salt-and-pepper noise.

These distances are illustrative effective distances, not measurements of the
real optical system. A page-layout reference image cannot establish pixel
pitch, magnification, propagation distance, or the real object size. Match the
simulator to raw acquisitions and device parameters before generating a
training corpus. The preview is not an annotated YOLO dataset.

Outputs in `compact_preview/`:

- `compact_full.png`: full image, 8-bit PNG.
- `compact_full_16bit.png`: same image with 16-bit storage.
- `compact_noiseless_16bit.png`: before camera noise, same display mapping.
- `compact_details.png`: six local crops, all using the full-image gray scale.
- Individual crop files: native arrays saved without enlargement.
- `parameters_and_checks.json`: configuration and isolated-screen diagnostics.

The camera uses Gaussian shot-noise approximation and read noise. Sensor
pixel-area integration is not modeled. Sixteen-bit storage does not establish
sixteen-bit physical sensor precision.

Ring diameter is an illustrative support measurement, not a YOLO box: each
isolated screen is propagated on a 2 um grid over a 2.048 mm field, and the
last radial bin with mean absolute intensity change at least 0.03 relative to
unit illumination determines the diameter. Annuli are examined within 0.75 mm
of the center. Overlap, actual background, camera noise, and saturation can
change visibility in the complete image. The local coarse/fine comparison
checks the intensity perturbation from an isolated screen at coincident grid
points; it does not establish full-scene convergence or real-data fidelity.

Small rings can disappear when a 2048-pixel image is reduced to 640 pixels.
Evaluate training-scale visibility and use suitable input resolution or
overlapping tiles, keeping all crops from one scene in the same dataset split.
