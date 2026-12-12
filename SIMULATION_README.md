# MATLAB near-field simulation samples

Run from this directory in MATLAB:

```matlab
simulate_nearfield_batch
```

This generates four reproducible 2048 x 2048 scenes: clear, mixed, weak, and
crowded. Results go into `simulation_literature_v1/`. An optional alternative
folder and scene count can be supplied:

```matlab
simulate_nearfield_batch(SceneCount=4, OutputFolder="my_simulation")
```

No additional toolboxes are required. The files in `nearfield_model/` must be
kept beside the entry point. Existing export scripts and their outputs are
preserved. Files with the same generated names in the chosen output folder
are overwritten on a repeated run.

## Physical model

- Scalar paraxial Fresnel transfer-function propagation, using the existing
  `fresnel_propagate.m` helper with global phase omitted.
- Three upstream thin-screen planes; screens on a plane multiply the complex
  field before propagation to the next plane. Fields interfere coherently.
- Upstream radii are sampled from 80 to 200 um, and plane distances from
  0.2 to 1.0 m, following the supplied chapter. Each scene has 28 screens,
  except the crowded scene with 48. Some positions form overlapping pairs.
- Circular to mildly irregular/elliptical screens have both amplitude and
  phase modulation. The 16 um edge transition is a model choice, not a
  measured device value or a claim of exact paper replication.
- Observation-plane intensity has a square super-Gaussian envelope and
  synthetic correlated texture. Background correlation scales are specified
  in meters and generated from fixed reference grids.
- Nine direct dark spots and two curved scratches act at the observation
  plane. Locations and sizes vary by scene; a pair of nearby dark patches
  forms a cluster. These targets do not undergo another propagation step.
- Fine-grid intensity is integrated over each detector pixel. High-count
  Gaussian shot-noise approximation, read noise, and rare impulse noise are
  applied after pixel integration.

The main imaging assumptions are:

| Parameter | Value | Source |
|---|---|---|
| Wavelength | 351 nm | Existing program, unverified for actual hardware |
| Output image | 2048 x 2048 | Simulation choice |
| Object-space pixel pitch | 16 um | Simulation choice |
| Object-space field width | 32.768 mm | Output size times object pixel pitch |
| Sensor pitch | 6.5 um | Illustrative imaging assumption |
| Magnification | 0.40625 | Sensor pitch / object pitch |
| Numerical subpixels | 2 x 2 per output pixel | Numerical integration choice |
| Propagation pitch | 8 um | Object pixel pitch / 2 |
| Padded propagation grid | 5120 x 5120 | Output field plus guard region |
| Padded field width | 40.96 mm | Numerical grid times propagation pitch |

The larger field makes the diffraction patterns occupy a smaller fraction
of the full image while retaining the chapter's propagation-distance range.
It does not establish the real camera's magnification or field of view. The
6--18 mm distances used by the earlier compact preview are not used here.

No sharpening, local contrast enhancement, histogram matching, empirical
alpha blending, or full-image blur is applied. The physical fields are not
replaced by drawn ring templates. No measured optical PSF is available; ideal
imaging plus detector-area integration is assumed. Appearance is not claimed
to reproduce a calibrated experimental system.

## Outputs

Each `scene_XXXX_STYLE` has:

- `.png`: 8-bit grayscale camera image.
- `_16bit.png`: the same camera values in 16-bit storage.
- `_noiseless_16bit.png`: integrated intensity before camera noise.
- `_background.png`: synthetic background before direct defects.
- `.json`: physical target records, imaging assumptions, numerical checks.
- `.mat`: configuration, camera image, integrated intensity, propagated ring
  intensity, synthetic background, direct intensity transmission, coordinates
  and checks. Large image arrays are stored as single precision after the
  double-precision optical calculation.

`overview.png` shows the four scenes. `detail_panels.png` shows six native
192 x 192 crops from the first scene, with the same [0,1] gray mapping as the
full image. The panel layout enlarges them for inspection; individual
`detail_*.png` files preserve native pixels. `manifest.json` indexes the batch.

The stored ring/background/direct components are separately pixel-averaged.
Their product is not exactly the integrated final intensity; the physically
correct fine-grid product is averaged to produce `physicalIntensity`.

Sixteen-bit PNG storage is not a claim of 16-bit effective sensor precision.
The MAT file retains unclipped noiseless intensity for quantitative analysis.

## Numerical checks

`numerical_checks.json` records:

1. Full-scene integrated-intensity change between 1 x 1 and 2 x 2 subpixels,
   evaluated inside the illuminated region with identical physical screens
   and background.
2. A larger-domain comparison on the 1 x 1 subpixel grid (256 versus 512
   guard pixels on each side).
3. Three isolated-screen probes at 8 um and 4 um propagation pitch, integrated
   to the same 16 um detector pitch. Relative error is measured on the
   intensity perturbation, so the constant plane-wave background does not
   hide the discrepancy.
4. Illustrative isolated-ring support diameters, using radial mean absolute
   intensity change >= 3% of unit illumination within 2 mm of the center.

Each full-scene propagation step is checked against the conservative full-band
TF limit. Per-step discrete energy error is also recorded. Energy conservation
alone does not prove spatial accuracy. These checks do not establish complete
full-scene convergence, real-data fidelity, a universal visible-ring boundary,
or YOLO box extents. `RunChecks=false` skips the extra diagnostic renders.

## Dataset boundary

These are simulation samples for visual and numerical review, not a labeled
YOLO dataset. The JSON target records are physical causes, not validated
detection boxes. Raw experimental backgrounds, imaging calibration, final
class/box definitions, grouped data splits and independent real test samples
are still needed for a training corpus.

Reference transcriptions and their uncertainties are in
`references/nearfield_chapter2/`. The sample brightness, contrast and noise
parameters are explicitly chosen model parameters; the ambiguous very weak
phase-screen constants and inconsistent array sizes from the chapter are not
copied into this simulation.
