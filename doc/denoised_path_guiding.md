# Denoised screen-space path guiding

Ray1 resolves the diffuse surface and jointly reprojects raw temporal moments
and the previous final spatial result from the same accepted taps. This
includes opaque surfaces behind transmissive primary hits. The diffuse
continuation proposal and sun-NEE PDF use the reprojected final result.
The temporal pass uses the reprojected raw moments.

The first-bounce diffuse proposal uses the NRD-Sample spherical guide with
a native draw on a below-surface guide hit. The native EON proposal is uniform
over the geometric hemisphere. When a spherical draw lands below it, two
fresh random numbers select the native direction.

On the geometric hemisphere, the density is
`p = beta * g + (1 - beta + beta * lowerMass) * p_native`.
Here `lowerMass` is the analytic probability of the spherical guide below
the surface. The incident estimator uses `Li / p`. Primary sun sampling and
continuation hits use the same `p` in the complementary balance weights.

Diffuse history uses eight tiled RGBA32UI planes. The writable spatial
history plane holds the reprojected final result before filtering begins.
A tagged geometry record supplies accepted coverage. Publication replaces
the writable history with the exact final FP16 moment packet. The guide
direction view reads the axis of that final packet.

`python -B tools/audit_denoised_path_guide.py` checks RT ordering, buffer
layout, reprojection ownership, and the complementary sun MIS paths.
