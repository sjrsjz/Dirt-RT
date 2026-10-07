# MaxEnt denoiser pipeline

Diffuse resolve publishes its final temporally resolved denoised direction/
energy moments directly into the next frame's screen-space guide cache.
The ReSTIR PG reservoir, compute stage, and two RT prewarm stages are removed.
Sampling, PDF evaluation, guiding strength and radiance-cache probe RIS remain
unchanged. See [the guide contract](../../../doc/denoised_path_guiding.md).

The existing sigma lane now distinguishes invalid light (-1) from valid light
with unknown uncertainty (-2). Unknown values never enter variance arithmetic;
known neighbors supply missing sigma estimates before actual-weight propagation; all-unknown neighborhoods
retain their light while bypassing variance-based rejection. Geometry rejection
remains active. Temporal response falls back to the ordinary history update.
Prepared/Filtered debug views show unknown uncertainty in neutral gray.
Variance diagnostics bypass vignette, entity overlays, bloom, exposure and
scene tone mapping; their only display transform is the sRGB encoding. This
keeps unknown gray from appearing as white speckles at high exposure.
See [ingress guard and validation](../../../doc/uncertainty_ingress_guard.md).

The normalized constant-correlation estimator is bounded by its endpoint
sigmas, including the existing known-sigma donor. Its final conversion permits
a narrow FP32 overshoot at the FP16 sigma cap; the general variance ingress
remains strict. See [sigma/ray measurements and the cap proof](../../../doc/bench_sigma_ray_analysis.md).

Temporal response is decided before the main six-pass denoiser. Variance
preparation first inserts the independent current observation into the
reprojected raw moments with `beta=1/(1+N_eff)`. The mean, second moment and
Kish count are updated together, giving `N_eff'=N_eff+1`. Observation variance
`V_mc` is evaluated and finite-sample corrected at each pixel before the
geometry-aware kernel averages known variances. Donors require `N_eff'>1`;
a single zero observation is not a known-zero noise estimate. Only when no
sufficiently weighted known donor exists does preparation pool raw moments
and Kish counts as a warmup proxy. This avoids counting different pixels'
mean lighting as temporal noise once temporal variances are available.
The reconstructed `V_mc` is attached to an independent Raw RT gate estimator. A
four-pass separable chain filters that estimator: H1/V1/H4/V4,
with nine taps per pass and weights `[1,3,6,9,10,9,6,3,1]/48`. This is the
convolution of two four-tap boxes and one three-tap box, evaluated directly
as nine taps. The first pair visits adjacent pixels; the second pair samples
the filtered patches at stride 4. Each of the four stride phases carries
exactly one quarter of the dense kernel's weight. Without rejection the
composite kernel decreases monotonically from its center, covers 41x41 pixels,
and has RMS radius 10.376 pixels. The earlier H1/V1/H8/V8 Gaussian trial covered
all pixels but left comb lobes: its stride-phase weight ratio was 3.695 on each
axis. Dense coverage alone did not establish a smooth kernel.
Offsets are fixed across pixels and frames. Its full MaxEnt light
distance supplies the light-rejection numerator. Gate rejection always uses
the filtered observation scale
`V_mc,center + V_mc,sample`, equivalent to `N_eff=1`; historical sample count
cannot collapse this branch's receptive field.

At the end of the gate chain, `d^2` compares the filtered current estimator
`C_G` with reprojected filtered history `H`. Under the explicit independent
current/history assumption its tolerance is `V_delta=V_G+V_H`. With
`beta=max(reprojectionFloor,1/(1+N_eff))`, the continuous response is
`alpha=beta+(1-beta) lambda d^2/(V_delta+lambda d^2)`. There is no hypothesis
test, hard threshold, observed-difference variance estimate, intrinsic variance,
or endpoint covariance term. The same alpha commits all raw
moments and the Kish count. That committed state, with
`V_est=V_mc/N_eff`, enters the main denoiser in the same frame.
The main seed uses the original center observation sigma in gate `CoCg.y`
when known. If it is unknown, it uses the gate's recovered observation sigma
in `CoCg.x` under the existing local-stationarity donor assumption. It never
uses the gate's filtered estimator sigma as raw observation uncertainty.

The encoder stores linear moment state `(E[R u], E[R], sqrt(E[R²]), N_eff)`. The filtered mean remains linear. Light differences use the Bures--Wasserstein geometry of its `2x2` PSD embedding, and MC variance uses the alpha=1 `g^-3` family only to close the missing `R²`-weighted angular moments. Lighting decoding remains a separate operation.

## Scheduling and transient images

| Composite | Domain | Operation | Reads | Writes |
| --- | --- | --- | --- | --- |
| 50 | Diffuse | Gate variance preparation | reprojected temporal moments, current Raw RT and geometry | `c3` geometry, `c5` Raw RT + temporally estimated `V_mc` |
| 51, 52, 53, 53_a | Diffuse | Gate H1/V1/H4/V4, nine taps each | `c3`, alternating `c5/c4` | opposite `c4/c5`; gate current in `c5` |
| 54 | Diffuse | Gate resolve and temporal commit | `c5`, Raw RT, reprojected raw/filtered histories | raw history, `c4` committed main input |
| 55-60 | Diffuse | Main A-Trous steps 1/2/4/8/16/32 | `c3`, alternating `c4/c5` | opposite `c4/c5`; final output in `c4` |
| 61 | Diffuse | Publish | `c4`, committed metadata | final filtered history and denoised guide |
| 62 | Reflection | Raw input adapter | RT reflection and geometry | `c6` Raw reflection |
| 63 | Reflection | History reprojection | `c6`, previous histories | `c5` raw reprojection, filtered reprojection scratch |
| 64 | Reflection | History staging | `c5` and reprojection scratch | reflection N1/N2 staging |
| 65 | Reflection | Gate variance preparation | staged temporal moments, current `c6` Raw RT and geometry | `c3` geometry, `c4` Raw RT + temporally estimated `V_mc` |
| 66, 67, 68, 68_a | Reflection | Gate H1/V1/H4/V4, nine taps each | `c3`, alternating `c4/c5` | opposite `c5/c4`; gate current in `c4` |
| 69 | Reflection | Gate resolve and temporal commit | `c4`, `c6`, staged and filtered histories | raw history, `c5` committed main input |
| 70-75 | Reflection | Main A-Trous steps 1/2/4/8/16/32 | `c3`, alternating `c5/c4` | opposite `c5/c4`; final output in `c5` |
| 76 | Reflection | Publish | `c5`, geometry and committed history | final filtered history and public reflection |

Every spatial pass reads geometry and one signal, then writes one signal. The
gate record carries four current-light moments, propagated estimator sigma,
virtual distance, and filtered observation sigma `sqrt(V_mc)` in CoCg.x. The main record
carries all six lighting components plus sigma and virtual distance.
No denoiser pass uses `bloomAtlas` or `bloomBlur`; those images belong to bloom.
`scratch_io.glsl` remains only for archived dual-stream audit fixtures. `c3` and
`c6` are reused after diffuse resolve. Image writes must be visible to subsequent
texture fetches at every pass boundary; neighborhood reads never alias writes.
The fourth stages use [Iris' alphabetic compute subpasses](https://github.com/IrisShaders/ShaderDoc/blob/master/passes/compute.md), followed by the
existing gate resolves. `allowConcurrentCompute=false` explicitly preserves
the required image-write/texture-fetch barrier between dependent dispatches.

The two spatial algorithms are separate. `result/` owns the six-pass
1/2/4/8/16/32 schedules, result accumulator, estimator-variance rejection and
its six correlation constants. `gate/` owns the fixed H1/V1/H4/V4 schedule,
observation-variance rejection, gate accumulator and its four correlation
constants. Diffuse
and reflection each use thin adapters over both unified implementations. The
only shared filtering code is `spatial_filter_common.glsl`, which contains
geometry/virtual-plane mechanics and correlation-free weighted-variance
arithmetic.

Ray1 prepares diffuse raw and filtered reprojections before composite50;
reflection performs its own surface/virtual reprojection in composite63. Gate
resolve computes `beta=max(reprojectionFloor,1/(1+N_eff))`, then raises it
with the continuous gate response before the main filter. Light-on and light-off response
therefore affect the visible result in the current frame. Debug views 23/36
show the baseline beta.

## Ownership and statistical invariants

Result-filter estimator variance uses the existing overlap correlations
(0, 0.09184833, 0.12613998, 0.13781854, 0.14262104, 0.14655028) as trial
initial values. They were calibrated for the earlier variance policy and
require recalibration for the new adaptive weights.

- Diffuse gate resolve (54) is the accepted raw-history commit point; temporal swap data before it is provisional. Composite 61 publishes filtered history.
- Reflection gate resolve (69) is the accepted raw-history commit point. Composite 64 temporarily stages raw reprojection in N1/N2, and composite 76 publishes filtered history.
- One spatial lighting signal owns tap acceptance and validity. Resolve reads its final colortex4 (diffuse) or colortex5 (reflection) output.
- Raw RT updates raw moments, `sqrt(E[R²])`, and Kish `N_eff`; the visible result always comes from the spatially filtered branch.
- `currentAlpha = 1` resets raw Kish `N_eff` to 1 for the next frame. Visible output always remains this frame's final A-Trous result.
- `standardDeviation` stores sqrt(estimator variance) at every spatial boundary. Gate preparation starts at `sqrt(V_mc)`; gate resolve divides the preserved observation sigma by `sqrt(N_eff)` once for the main seed. Each main pass propagates actual squared weights with its existing constant-correlation overlap closure.
- A-Trous light rejection uses squared Bures distance divided by `V_est,center + V_est,sample`. Both numerator and denominator scale linearly with radiance; endpoint cross-covariance is approximated as zero.
- Each A-Trous step uses the same configured light sensitivity. Fixed cumulative confidence multipliers and filtered/spatial Neff propagation have been removed.
- Variance preparation averages known temporal observation variances, each evaluated with its own finite-history correction before pooling. Only neighborhoods without sufficiently weighted known donors use pooled temporal `E[R u]`, `E[R]`, `E[R²]` and Kish `N_eff=W²/sum(w_i²/N_i)`. This warmup proxy can include spatial signal variation and assumes local stationarity; it is not an independent measurement of same-pixel temporal noise.
- Gate spatial rejection compares neighboring independent-current gate estimates. Its denominator always uses un-divided observation variances, so `N_eff -> infinity` does not reduce gate support.
- Gate estimator variance uses correlations `(0, 0, 0.1059452438, 0.1059452438)`. `tools/estimate_gate_pass_correlations.py` expands the actual GPU H1/V1/H4/V4 taps into raw-pixel weights and solves the recursive closure for homogeneous independent unit noise. The first orthogonal pair has disjoint support; repeated axes overlap at stride 4. The final unit-noise variance is `0.00139756590`, equivalent to 715.53 independent equal-weight samples in this fixture. Actual FP16 GPU propagation matches the scalar reference within 0.06% at every stage. Geometry and adaptive light rejection remain outside this structural calibration; it does not establish game-scene covariance or visual stability.
- Temporal response compares `C_G` and `H` with `d²` and `V_G+V_H`, then applies `alpha=beta+(1-beta) lambda d²/(V_G+V_H+lambda d²)`. Gate resolve uses this alpha to mix reprojected raw moments with Raw RT, update `E[R²]` and Kish `N_eff`, and construct the main input with `V_mc/N_eff`.
- Filtered history is updated directly as `H_filtered <- D_final_atrous`. Because the main input is the alpha-committed raw mean, raw and filtered state use the same temporal response weight.
- Spatial geometry keeps the existing ABI but carries a valid unit count for both gate and main chains. Estimator scaling lives entirely in signal sigma; material boundaries are not a denoiser rejection condition.
- `rootMeanY2` always means `sqrt(E[R²])`.
- `E[R u]`, `E[R]`, `CoCg`, and `E[R²]` are linear encoder/latent moments. Every temporal, reprojection, branch, and spatial moment combination is a normalized weighted sum; uncertainty propagation, Kish `N_eff`, and the read-only Bures variance closure are nonlinear.
- MC observation variance is derived read-only from `(E[R u], E[R], E[R²], N_eff)`. The empirical `E[R²]` retains radial firefly energy; the `g^-3` joint model supplies `E[R²u]` and `E[R²uu^T]`. The result must never be inverted to reconstruct `E[R²]`, and realizability projection remains local to distance/closure evaluation rather than modifying history.
- Temporal reprojection reconstructs moments and Kish effective samples; it never linearly interpolates `N_eff`.
- Diffuse reprojection uses the tangent-plane footprint and normalized bilinear moment weights. Its area Jacobian reduces raw Neff and inflates stored estimator variance for footprint loss. Filtered-history reconstruction uses correlation 1, as does the surface/virtual branch mixture, to account conservatively for overlap in a fixed metric.
- Reflection hit distance is a per-frame virtual-motion tracking guide. It is never mixed with the lighting alpha.
- Exact delta mirrors accept only virtual-motion history; failed virtual reprojection resets history instead of falling back to surface motion.
- The temporal response is a bounded function of the independently filtered gate current, reprojected filtered history, and their estimator variances. Changes to it require validation and explicit documentation.
- Fixed estimator and pipeline constants live in `internal_constants.glsl`; they are code invariants, not shader-pack options.

The main chain preserves its image formats, spatial weights, and six A-Trous
steps. The gate adds four 8x8 separable dispatches and one resolve dispatch per
domain while reusing `colortex3/4/5` and existing history planes. Buffer-object
sizes and persistent raw, geometry, and filtered-history layouts remain intact.

## Numerical audit

Run `python tools/estimate_gate_pass_correlations.py`, then
`python tools/audit_gate_cross.py` for production-tap expansion, independent
convolution and unit-noise variance references, monotone impulse shape,
balanced stride phases, frame invariance, and vertical, diagonal and one-pixel
geometry discontinuities. Reports stay under `temp/gate_cross_grid_20261006/`.
The earlier stride-8 trial and its kernel report are preserved there as
`baseline_shaders/` and `baseline_overlap.json`. With
`--baseline temp/gate_cross_grid_20261006/baseline_shaders --width 1920 --height 1080`
the audit also measures paired synthetic gate-chain timings. Four passes use
36 signal samples. The smaller footprint raises homogeneous estimator noise
relative to the stride-8 trial, and its overlap constants must be updated
with the kernel; no performance improvement is claimed.


Run `python tools/audit_variance_edges.py --require-zero` for deterministic
two-surface and small bright-patch counterexamples. The actual GPU stages
50-60 must retain exactly zero variance through preparation, gate and main
filtering, including black pixels, depth discontinuities and partial groups.
The same audit checks a nonzero-noise case against a scalar variance oracle
and retains the no-history spatial fallback. Before per-pixel variance
evaluation, these constant-in-time scenes produced prepared variances near
8000 and spread false uncertainty into the final filtered output.

Run `python tools/audit_filtered_variance.py` for the recovered gate observation
fallback (with and without history), HDR/low-light result-chain propagation
and all six variance display paths. `--baseline` reproduces the old center-only
selection in an isolated shader without changing production files. These are
synthetic GPU checks; they do not establish the cause of a particular game frame.

Run `python tools/audit_single_stream_denoiser.py` for linked spatial bindings,
chroma/unknown-sigma propagation, response bounds, final publication and debug
isolation on the GPU. Run `python tools/audit_shader_pipeline.py` for all entry
points. `tools/audit_estimator_variance.py` retains the earlier mathematical audits. The previous
tools/calibrate_bures_pass_correlations.py reproduces the historical policy,
not the current estimator-variance runtime. Its
[results](../../../doc/calibration/README.md) remain archived.

Run python tools/audit_bures_g3_denoiser.py from the shader-pack root. The
audit compares the elementary distance with an independent 2x2 matrix-square-
root implementation, checks the g^-4 angular moments by quadrature, verifies
the local-metric contraction and exposure homogeneity, demonstrates spatial
mean contamination from pooling moments first, and stress-tests the
cancellation-free FP32 variance form.

## TODO

- Calibrate the `g^-3` Bures closure against independent temporal pairs. Spatial transfer of known noise assumes local stationarity; the no-donor warmup proxy can still confuse spatial signal variation with Monte Carlo variance.

## Unified spatial execution

Both domains use the same virtual-plane reconstruction, tap processing and
estimator propagation. Steps 1/2/4 use 16x16 groups; steps 8/16/32 use 8x8 groups
with a shared virtual-position tile. Roughness is input data, not a compile-time
domain switch. Storage bindings and diagnostic outputs belong to the adapters.

Small groups cooperatively reconstruct an FP32 primary-ray tile with side
`16 + 2 * step`: 18, 20 or 24 pixels. The halo covers both spatial taps and
the four virtual-normal neighbors. All 256 invocations populate the tile and
reach its barrier before any bounds or validity return. A `vec2` plus a float
stores each ray without vec3 padding. `geometry.glsl` reads this tile for small
steps and retains direct reconstruction for large sparse Poisson gathers.
Projection jitter, normalization and world rotation use the existing formula;
there is no new direction quantization or persistent geometry field.

The small kernel encodes each offset component plus one in two bits per tap
inside integer constants, replacing dynamically indexed offset/weight arrays.
It preserves the order `(-1,-1), (0,-1), (1,-1), (-1,0), (1,0), (-1,1),
(0,1), (1,1)` and the original diagonal/axis weights `0.44445` / `0.66667`.
This changes lookup representation, not tap positions, accumulation order or
the filter's rounded coefficients.

Every spatial step accumulates and publishes the same complete signal. The
last step writes its ordinary lighting destination in all debug views; views
25/38 observe the sigma that resolve actually publishes.

`denoiserSpatialPreparedSignalWordsValid` is restricted to the closed chain
from variance preparation through spatial ping-pong. Preparation sanitizes
inputs, spatial resolve sanitizes its outputs, and invalid stores use the
canonical sigma -1. Sigma at these boundaries is therefore finite nonnegative,
-1 (invalid), or -2 (valid light with unknown variance). The spatial check may
reject the FP16 -1 word directly, followed by trusted unpacking; the lighting signal
and the separate geometry checks still participate in tap acceptance. It is
not a validator for arbitrary bits or unsanitized external input. History,
reprojection and final resolve retain their checked entry points and full
validation contracts. Adding another spatial producer requires establishing
the same sanitization boundary before using the compact predicate.

`debug_buffer.glsl` produces only fields required by the compile-time
`DEBUG_VIEW`. Inactive fields are unspecified; they must not feed renderer state
or be interpreted as outputs of the current frame.

`result/tap.glsl` and `gate/tap.glsl` are separate neighborhood loop bodies.
They retain loop rejection directly, avoiding the driver control-flow regression
observed in the former implementation when passing the guide and accumulators through a helper function.
`variance_prepare.glsl` owns the moment closure and pass orchestration;
`variance_tile.glsl` owns cooperative staging and spatial moment pooling.

Variance preparation encodes tile validity in the sign bit of its nonnegative
surface distance (negative zero is canonicalized). This avoids 484 validity uints;
invalid tile entries are rejected before their uninitialized moment lanes are read.
The tile stores a decoded ray and distance in vec4. Octahedral quantization is
preserved, but each ray is normalized once per tile entry instead of repeatedly
in every 7x7 neighborhood. This uses two extra shared words per entry; gfx1100
reports 13,824 LDS bytes versus 9,728 for the encoded-ray intermediate version.
The persistent geometry and signal formats are unchanged. Distance comparisons
prepare the center PSD state once, retaining the stable rationalized metric.

`tools/audit_post_pipeline.py` supplies the production OpenGL source expansion
and synthetic producer used by the single-stream audit. Its old cross-tree
bitwise comparisons describe the earlier dual-stream optimization work, not
algorithmic equivalence to this change.

`tools/benchmark_spatial_chain.py` supports single- and dual-stream source trees.
It times real consecutive spatial dispatches with Iris barriers and READ_WRITE
image bindings. GPU copies restore inputs outside each query; AB/BA results are
read after the entire batch. Distinct output algorithms are not compared for
numerical equality. These are synthetic costs, not in-game frame timings.
