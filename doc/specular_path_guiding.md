# Primary specular path guiding

The primary non-delta GGX reflection pass can mix its native visible-normal
distribution function (VNDF) proposal with the previous final denoised
specular state. The stored state represents the measure

```text
dnu(wi) = q_vndf(wi) Li(wi) dwi.
```

Its MaxEnt reconstruction is therefore a directly usable importance proposal
for the incident radiance already weighted by the native GGX proposal. The
runtime mixture is

```text
p(wi) = (1 - beta + beta * lowerMass) q_vndf(wi) + beta g_qLi(wi).
```

This density applies on the geometric hemisphere. `lowerMass` is the
spherical guide's probability below the surface. Such a draw falls back to
a fresh VNDF sample, with `beta <= 0.75`.

`beta` is the user strength multiplied by directional concentration and valid
reprojection coverage. Geometry, versioned material identity, motion validity,
plane distance, and the current-frame surface footprint are checked per
bilinear history tap. Invalid history gives `beta = 0`, exactly recovering the
original VNDF sampler. Delta reflection also remains on its analytic path.

The estimator keeps two first-bounce factors separate:

```text
transport weight = f NoL / p
qLi response     = f NoL / q = F (G2 / G1)
stored atom      = (transport contribution) / (qLi response) = q Li / p.
```

The response uses the cancelled analytic form, avoiding a numerical `0/0`
when the guide samples outside a narrow VNDF peak. The VNDF PDF uses the
squared half-vector cross product to retain small angles near this peak.
Sampling the atom under `p` has expectation `q Li`, so the existing qLi
denoiser and two-fetch GGX decoder retain their measure. The primary sun
sample and the continuation hit use complementary balance weights with
the same `p`. The sun sample contributes to the same `q Li` incident measure.

Ray0 reprojects the previous final reflection moments from N3 into the N4
scratch plane for the primary reflection continuation. Ray2 reads the
prepared proposal and its valid coverage. The specular denoiser then builds
its surface and virtual reprojections and reuses N4 for tracking metadata.
All transforms use the Vulkanite camera convention.
`SPECULAR_PATH_GUIDING_STRENGTH = 0` selects the VNDF-only proposal.

`python -B tools/audit_specular_path_guiding.py` checks mixture-PDF algebra
and source wiring. `python -B tools/audit_shader_pipeline.py` compiles the
shader entry points.
