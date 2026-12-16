# Verifying a weak second center in overlapping Fresnel diffraction patterns by single-source tangent projection

Working manuscript · Numerical study · 16 December 2026

## Abstract

A slightly displaced or deformed single-source fit can leave a structured residual that resembles a second diffraction pattern. We investigate when a second center inferred from one intensity image warrants retention. A convolutional network estimates fringe contrast. A coherent fit proposes circular and elliptical envelopes for one or two sources. We project both the measured discrepancy and the predicted change due to a second source away from the local parameter derivatives of the single-source intensity. Their residual alignment, weighted by the improvement in fit, is used to reconsider rejected pairs. We transferred the decision thresholds unchanged to a separate hard-disk Fresnel simulator with photon and read noise. Across 72 test geometries, the product score localized both centers within one pixel in 888 of 1,152 paired-source images, compared with 873 for fit improvement alone. The paired difference was 1.30 percentage points (95% geometry bootstrap interval 0.69 to 2.00). Both rules split one of 576 isolated sources. All 15 additional successes occurred on curved fringe backgrounds. A secondary rule evaluating three factors before refinement recovered 899 pairs. The results support projection as evidence for retaining a second source under structured backgrounds. The preferred evaluation order and the sensitivity to isolated weak sources remain open.

## 1. Introduction

A single coherent intensity exposure encodes interference between the illuminating wave and every perturbation, as well as interference among perturbations. For two nearby centers the visible maxima need not coincide with either center. A flexible one-source model can absorb part of the weaker pattern. Conversely, errors in its position or shape can produce false evidence for another source.

Learned localization of overlapping diffraction patterns has been explored for laser damage [1]. Inverse approaches to particle holography fit physical image models under restricted visibility [2], and hybrid systems combine neural localization with physical characterization [3]. Suppression of nuisance subspaces is established in signal detection [4]. Our question concerns a specific decision within such a pipeline. Given the same two hypotheses and output coordinates, does a second pattern explain a component of the observation that a local adjustment of the first pattern cannot reproduce?

We study the decision on a single 256 × 256 pixel crop with up to two sources and no reference exposure. We separate counting errors from localization errors and preserve paired views of the same exposure. The model receives no source count, propagation distance, window label or true separation.

## 2. Methods

### 2.1. Coherent proposals and gain

A compact fully convolutional network maps normalized intensity to a contrast estimate $F$ and an auxiliary center heatmap. Pixel rearrangement halves the spatial resolution before seven 24-channel convolutional layers with SiLU activations. The readout restores the original grid. Training used 2,048 simulated 64 × 64 crops with zero to three perturbations, AdamW for 2,000 steps, batches of 12 and an initial learning rate of 0.002. The loss adds mean squared fringe error to six times a weighted heatmap error. The three frozen networks share the training data. The heatmap provides a separate control.

For offsets $(x_j,y_j)$ from center $j$, let $r_j^2=x_j^2+y_j^2$. We approximate the normalized intensity with a softened circular-aperture envelope and a common phase curvature $\kappa$,

$$
M_n=\left|1+\sum_{j=1}^n b_j A(t_j)\exp(i\kappa r_j^2)\right|^2,\qquad
A(t)=\frac{2J_1(\sqrt t)}{\sqrt t}\exp(-0.009t),
$$

$$
t_j=w_j\left[r_j^2+u_j(x_j^2-y_j^2)+2v_j x_j y_j\right].
$$

Here $A(0)=1$, $b_j$ is complex, and $w_j$ is positive. Setting both quadrupole parameters to zero gives the circular model. The elliptical alternative changes the envelope while retaining the radial phase. The coherent sum preserves the cross term. This approximate inverse model differs from the disk integral used for evaluation.

A chirp correlation maximum initializes one source. A residual peak between 4 and 19 pixels from the first estimate seeds the second. We optimize the two counts and compare shape alternatives on a common visible checkerboard subset within 23 pixels of the first fit. For $m_n=M_n-1$, the score is

$$
L_n=2\langle F,m_n\rangle-\|m_n\|^2-0.10n\,\mathbf{1}_{\rm ellipse}.
$$

We retain the highest score for each count. With no available single above 0.06 and no double above 0.12, the output is empty. A sole surviving hypothesis in the absence of a competing fit determines the count. Otherwise the initial decision uses the raw-image projection below. The network and initialization see the full crop, so the checkerboard evaluation cannot be treated as an independent sample.

### 2.2. Evidence beyond a single-source perturbation

Let $H$ subtract the mean of four axial neighbors at a distance of two pixels from each valid sample. For an observed positive image $X$ and model intensities $M_1,M_2$, define

$$
r_X=H(\log X-\log M_1),\qquad d=H(\log M_2-\log M_1).
$$

A multiplicative scale cancels under $H$. The implementation floors raw gray values at one and normalized model intensities at 0.15. The local single-source nuisance matrix is $J=H[\operatorname{diag}(1/M_1)\,\partial M_1/\partial\theta]$ with the same denominator floor. Its eight columns represent both coordinates, real and imaginary amplitude, log width, both envelope quadrupoles and phase curvature. Even a selected circular fit permits local quadrupole perturbations in this check.

A small parameter displacement adds approximately $J\Delta\theta$ to the predicted log signal. In the retained column space, $P=I-JJ^+$ removes this first-order term. We normalize columns before least squares and discard relative singular values below $10^{-6}$. The score is

$$
S_X=\frac{\langle P r_X,P d\rangle}{\|P r_X\|\ \|P d\|}.
$$

Both vectors are projected so that alignment cannot be earned by the component of the proposed change that the single source can mimic. A projected norm below $10^{-9}$ yields a score of −1. This test is local. An incorrectly selected first center or large deviations from the fitted envelope can invalidate the linear approximation. Adaptive proposals and spatially correlated noise preclude a calibrated likelihood interpretation.

### 2.3. Retaining and reconsidering pairs

When both fits exist and the image passes the empty test, the reference pipeline accepts pairs with raw $S_I>0.324319$. It updates accepted coordinates using $0.25F+0.75B$, where $B$ is a spectral contrast estimate. We reflect-pad log intensity by 16 pixels, cap Fourier magnitudes at 2.5 times their mean in the 50–70 bin annulus, apply a radial high-pass filter, invert the transform and exponentiate back to contrast.

For rejected pairs define $G=[L_2-L_1]_+$ with $[z]_+=\max(z,0)$. We refit the double on $(1-\alpha)F+\alpha B$ for a maximum of 12 fit evaluations. With $C$ denoting clipping to the unit interval, initial fitted separation $s$ and standard deviation $\sigma$ of log intensity after subtraction of a Gaussian blur of width 3 pixels, we use

$$
\alpha=0.10+C((\sigma-0.014)/0.017)\,[0.30+0.35C((s-6)/2)].
$$

An invalid update, including separation below 4 pixels, reverts to the original double. We keep the single fit fixed and recompute the projected cosine on the spectral image $X_B=128\max(1+B,0.15)$ with the updated double. Our primary decision accepts the pair when $G[S_{X_B}]_+>0.03056945$. The gain-only control uses $G>0.19658837$. Both output the same updated coordinates when accepted. Another control uses only $S_{X_B}>0.31743545$. Three-factor rules also multiply by the positive raw-image cosine and evaluate both cosines either before or after refitting. All comparisons preserve pairs already accepted by the reference pipeline.

An earlier experiment replacing the original decision outright failed, yielding 374 versus 1,173 complete pairs among 1,536 images. We subsequently used those data for development. Each reconsideration rule received its own threshold at the seventh largest eligible isolated-source score across 3,072 development decisions (1,024 images and three networks), allowing at most six additional splits under strict inequality. A separate follow-up on the earlier simulator yielded 1,075 versus 1,056 complete pairs out of 1,280 for the post-refit three-factor rule and gain alone. The current study fixed the simpler two-factor comparison before test inference. We keep all three experiments separate.

### 2.4. Independent numerical image formation

We integrated a unit plane wave perturbed by nonintersecting circular disks. For coordinates relative to a disk center, its normalized response is

$$
D_R(x,y)=\frac{k}{i\pi}\int_{-R}^{R} e^{ik(y-v)^2}
\int_{-\sqrt{R^2-v^2}}^{\sqrt{R^2-v^2}} e^{ik(x-u)^2}\,du\,dv .
$$

The inner integral uses the Fresnel sine and cosine primitives. Substituting $v=R\sin\theta$ permits 80-point Gauss–Legendre quadrature for the outer integral. We sample $k$ uniformly from 0.018 to 0.027 rad/px² and radii independently from 2.25 to 2.88 px. The recorded signal starts from $|1-0.55D_{R_1}-0.55\rho e^{i\phi}D_{R_2}|^2$, with absent terms omitted and each response evaluated at its own offset. The ratio $\rho$ specifies perturbation amplitude, not measured peak intensity. At 6 px the object disks are still disjoint.

The detector averages a 2 × 2 grid within each pixel, followed by Gaussian blur with standard deviation 0.60 px. A slowly varying background and fixed multiplicative noise are shared across targets within a geometry. The textured condition adds four curved sinusoidal modulations. For resulting intensity $Y$, independent Poisson counts of mean $11000Y$ and Gaussian read noise of standard deviation 13 counts are added, scaled by $142/11000$, rounded and clipped to 8 bits.

The on-axis identity $D_R(0,0)=1-\exp(ikR^2)$ and an independent radial Bessel integral check the solver. For 18 calibration geometries at 6 px the largest absolute intensity difference between 80 and 140 nodes was below $1.7\times10^{-14}$. The largest within-image RMS difference between 2 × 2 and 4 × 4 sampling was $3.88\times10^{-4}$. These tests characterize numerical convergence only.

### 2.5. Evaluation

Each geometry yields two background conditions and two windows per exposure, shifted by 128 pixels to move the source region toward an edge. Their overlap is pixel-identical. Each combination includes an empty image, each isolated source, and pairs at 6, 8, 10 and 12 px. We crossed $\rho\in\{0.30,0.45,0.60\}$ with $\phi\in\{-45^\circ,0^\circ,45^\circ\}$, using eight test geometries per cell. The calibration and test sets contain 18 and 72 distinct geometries, respectively.

Complete localization requires the correct count and one-to-one Euclidean errors at most 1 px. We resampled paired differences by geometry 10,000 times (seed 931) for percentile 95% intervals. The primary criterion required a positive lower bound against gain alone for network 871001 and no more than a one-percentage-point observed increase in isolated-source splits versus no reconsideration. This split constraint describes the observed sample. Secondary comparisons have no multiplicity adjustment. For seed averages we first averaged predictions' success indicators within geometry.

Only three auxiliary baselines used the 504 new calibration crops. We maximized the equally weighted mean of empty, single and pair success with at most one false alarm among 72 empty crops and one split among 144 singles. A post hoc network removal control replaces $F$ with $B$ throughout without retuning.

## 3. Results

![Paired localization results and sensitivity to the choice of scoring rule](results/outcomes.png)

**Figure 1.** (a) Complete localization of single and paired sources under different processing routes. (b) Reconsideration on structured backgrounds. (c) Success by perturbation amplitude ratio, with different geometries across ratios. (d) Paired differences in percentage points for the product score against three controls. Diamonds show means over shared images.

| Reconsideration rule | Complete pairs /1,152 | Complete singles /576 | Split singles /576 |
|---|---:|---:|---:|
| None | 856 | 440 | 1 |
| Gain only | 873 | 440 | 1 |
| Projection only | 872 | 440 | 1 |
| Gain × projection, post-refit | 888 | 440 | 1 |
| Three factors, post-refit | 889 | 440 | 1 |
| Gain × projection, pre-refit | 892 | 440 | 1 |
| Three factors, pre-refit | 899 | 439 | 2 |

The primary rule gained 15 complete pairs and lost none relative to gain alone (75.78% to 77.08%). The absolute increase on textured images was 2.60 percentage points [1.39, 3.99]. Both methods succeeded on 512 of 576 smooth-background pairs. All listed rules rejected all 288 empty crops. Relative to no reconsideration, 32 of the 37 newly accepted pairs met the coordinate criterion. The other five had correct counts but excessive coordinate error.

Of 2,304 true centers in paired images, 2,038 were matched within one pixel and 2,142 within three pixels. Two predictions were unmatched at three pixels. Conditional on three-pixel matching, the median and 95th percentile errors were 0.237 and 0.988 px, compared with 0.237 and 0.983 px for gain alone. Across all paired images, 160 were undercounted and 104 had a correct count but failed the one-pixel criterion.

The two additional network seeds gave 911 versus 886 and 903 versus 879 complete pairs for the primary rule versus gain. The three-network average difference was 1.85 points [1.01, 2.89]. The pre-refit three-factor score delivered 899, 917 and 908 complete pairs. The product score trailed this secondary comparator by an average 0.64 points [0.14, 1.16].

![Paired interior and edge windows from the same exposure](results/example.png)

**Figure 2.** A selected 6 px pair on a textured background (geometry 931030). The two rows show identical 28 × 28 pixel camera regions embedded in different 256 × 256 windows. Yellow crosses and cyan circles denote actual and recovered centers. Both decisions recover the pair count, but the maximum matching error changes from 2.67 to 0.47 px. This example illustrates sensitivity to context. Across all geometries, interior windows were more successful than edge windows (494 versus 394 of 576).

At 6, 8, 10 and 12 px, the product rule succeeded on 194, 225, 242 and 227 of 288 images respectively. At 6 px the gain over the primary comparator was only two images, with a difference interval of [0.00, 1.74] percentage points. At amplitude ratios of 0.30, 0.45 and 0.60 we observed 224, 307 and 357 successes out of 384. These are descriptive strata.

| Processing route | Complete singles /576 | Split singles | Complete pairs /1,152 |
|---|---:|---:|---:|
| Auxiliary heatmap | 374 | 5 | 263 |
| Fourier band clipping and fit | 311 | 6 | 193 |
| Learned restoration and fit | 416 | 3 | 658 |
| Spectral replacement with full verification | 523 | 0 | 640 |
| Learned restoration with full verification | 440 | 1 | 888 |

Replacing learned restoration with spectral processing decreased pair success by 21.53 points [17.19, 26.04] but increased single success by 14.41 points [11.28, 17.71]. Isolated weak sources account for 82 of the 83 additional complete singles. The hybrid method missed 126 weak singles entirely.

A single-threaded FP32 CPU run on an AMD EPYC 9V74 used 24 warm-ups and a randomized pass over all 2,016 test images at batch size one. Median and 95th percentile times were 17.21 and 20.25 ms for network inference and 54.92 and 65.28 ms from in-memory image to coordinates. Initialization and disk access were excluded. The compact implementation matched every archived prediction to an absolute coordinate tolerance of $10^{-5}$ px.

## 4. Discussion and conclusion

Projection contributes a measure of whether a second fit explains the direction of unexplained fringe variation. Gain measures how much the model improves its fit. Their combination transferred to a second simulator under the same development thresholds. The effect was concentrated on structured backgrounds. The matched error distribution changed little, so the principal benefit was higher complete-pair recovery. Higher success for the pre-refit three-factor control also cautions against attributing the benefit to processing order.

The spectral replacement experiment suggests a specific next test. An isolated weak pattern may disappear during restoration even when the spectral estimate supports it. A verifier restricted to rejected pairs cannot recover a crop that already failed the empty test. An independently calibrated single-source check on these crops could be tested against both empty false alarms and false splits. The replacement control used thresholds developed with a learned signal, and the auxiliary heatmap was trained jointly with restoration. Neither comparison establishes a general ranking of learned and analytic methods.

The study is restricted to synthetic, local, at-most-two-source images. Transfer changes several parts of the forward model simultaneously. The experiment does not identify their individual effects, validate a physical resolution limit, or measure performance on experimental images. A calibrated optical measurement would be needed to convert pixel errors into object-space uncertainty.

## Data and code availability

The [reproduction guide](README.md) links the image generator, evaluation records, thresholds and hardware log. The [internal protocol](protocol.md) predates test inference. The [earlier failed comparison and follow-up](../dense_v11/README.md) document development decisions.

## References

1. Z. Li et al., “Three-dimensional laser damage positioning by a deep-learning method,” *Optics Express* **28**, 10165–10178 (2020). [DOI](https://doi.org/10.1364/OE.387987)
2. F. Soulez et al., “Inverse problem approach in particle digital holography: out-of-field particle detection made possible,” *JOSA A* **24**, 3708–3716 (2007). [DOI](https://doi.org/10.1364/JOSAA.24.003708)
3. L. E. Altman and D. G. Grier, “CATCH: Characterizing and Tracking Colloids Holographically Using Deep Neural Networks,” *J. Phys. Chem. B* **124**, 1602–1610 (2020). [DOI](https://doi.org/10.1021/acs.jpcb.9b10463)
4. L. L. Scharf and B. Friedlander, “Matched subspace detectors,” *IEEE Transactions on Signal Processing* **42**, 2146–2157 (1994). [Article](https://mountainscholar.org/bitstream/10217/740/1/ECElls00006.pdf#page=1)
