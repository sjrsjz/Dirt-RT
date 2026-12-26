#ifndef DIRT_RT_RC_MOMENTS_GLSL
#define DIRT_RT_RC_MOMENTS_GLSL

// Per-channel spherical averages. D = E[L (ww^T - I/3)] is symmetric
// and traceless. Keep all nine moments linear until after temporal filtering.
struct RcMoments {
    vec3 energy;
    vec3 vx, vy, vz;
    vec3 xx, yy, xy, xz, yz;
};

RcMoments emptyRcMoments() {
    vec3 z = vec3(0.0);
    return RcMoments(z, z, z, z, z, z, z, z, z);
}

void accumulateRcIncident(inout RcMoments m, vec3 value, vec3 w) {
    if (any(isnan(value)) || any(isinf(value))) return;
    vec3 L = clamp(value, 0.0, 32000.0);
    m.energy += L;
    m.vx += L * w.x;
    m.vy += L * w.y;
    m.vz += L * w.z;
    m.xx += L * (w.x * w.x - 1.0 / 3.0);
    m.yy += L * (w.y * w.y - 1.0 / 3.0);
    m.xy += L * (w.x * w.y);
    m.xz += L * (w.x * w.z);
    m.yz += L * (w.y * w.z);
}

RcMoments mixRcMoments(RcMoments a, RcMoments b, float t) {
    return RcMoments(mix(a.energy, b.energy, t),
        mix(a.vx, b.vx, t), mix(a.vy, b.vy, t), mix(a.vz, b.vz, t),
        mix(a.xx, b.xx, t), mix(a.yy, b.yy, t), mix(a.xy, b.xy, t),
        mix(a.xz, b.xz, t), mix(a.yz, b.yz, t));
}

// Second-order g^-3 prior from the 9DOF white-box model, without the NN.
// Compute in unnormalized units, using FP32 for all products of FP16 moments.
// Multiplying the clamped cosine response by four gives E/pi for sphere means.
vec3 rcIndirectIncident(RcMoments m, vec3 n) {
    vec3 w = max(m.energy, vec3(0.0));
    vec3 c = clamp(n.x * m.vx + n.y * m.vy + n.z * m.vz, -w, w);
    vec3 zz = -m.xx - m.yy;
    vec3 dx = m.xx * n.x + m.xy * n.y + m.xz * n.z;
    vec3 dy = m.xy * n.x + m.yy * n.y + m.yz * n.z;
    vec3 dz = m.xz * n.x + m.yz * n.y + zz * n.z;
    vec3 h = n.x * dx + n.y * dy + n.z * dz;
    vec3 trD2 = m.xx*m.xx + m.yy*m.yy + zz*zz
        + 2.0 * (m.xy*m.xy + m.xz*m.xz + m.yz*m.yz);
    vec3 nD2n = dx*dx + dy*dy + dz*dz;
    vec3 even = 0.25 * w + (15.0/32.0) * h +
        ((25.0/112.0) * nD2n - (25.0/64.0) * h*h - (5.0/224.0) * trD2)
        / max(w, vec3(1e-15));
    // The exact even part lies in [max(|c|,q), sqrt(w*q)] / 2.
    // Allow for quantization at the single-direction and black boundaries.
    vec3 q = clamp(w / 3.0 + h, vec3(0.0), w);
    vec3 lo = max(abs(c), q);
    vec3 hi = max(lo, sqrt(w*q));
    return 2.0 * (c + clamp(2.0 * even, lo, hi));
}

#endif
