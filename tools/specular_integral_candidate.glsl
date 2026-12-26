// Standalone compute benchmark candidate for the proposal-weighted GGX decoder.
const float SPECULAR_INTEGRAL_PI = 3.141592653589793;

struct SpecularIntegralKernel {
    float noV;
    float smithV;
    float alpha2;
    float eta;
};

SpecularIntegralKernel specularIntegralKernel(float alpha, float noV, float eta) {
    float a2 = alpha * alpha;
    return SpecularIntegralKernel(noV, sqrt(fma(1.0 - a2, noV * noV, a2)), a2, eta);
}

// q, l and d are homogeneous coordinates for VoH^2, NoL and 1. The
// pulled-back density is d/(4*pi), so only Fresnel needs the division by d.
vec3 specularIntegralNode(SpecularIntegralKernel kernel, vec3 qld) {
    float l = max(qld.y, 0.0);
    float d = max(qld.z, 1e-20);
    float smithL = sqrt(fma(1.0 - kernel.alpha2, l * l, kernel.alpha2 * d * d));
    float m = d * l * (kernel.noV + kernel.smithV)
        / max(l * kernel.smithV + kernel.noV * smithL, 1e-30);
    float c2 = clamp(qld.x / d, 0.0, 1.0);
    float c = sqrt(c2);
    float e = 1.0 - c;
    float e2 = e * e;
    float dielectric = 0.0;
    if (kernel.eta != 1.0) {
        float eta2 = kernel.eta * kernel.eta;
        float tc = sqrt(max(fma(eta2, c2, 1.0 - eta2), 0.0));
        vec2 p = kernel.eta * vec2(c, tc);
        vec2 q = vec2(tc, c);
        vec2 r = (p - q) / max(p + q, vec2(1e-4));
        dielectric = 0.5 * dot(r, r);
    }
    return m * vec3(dielectric, e2 * e2 * e, 1.0);
}

void specularIntegralFrame(vec3 z, vec3 toward, out vec3 x, out vec3 y) {
    vec3 side = cross(z, toward);
    if (dot(side, side) < 1e-12) {
        vec3 helper = abs(z.z) < 0.9 ? vec3(0, 0, 1) : vec3(1, 0, 0);
        side = cross(z, helper);
    }
    y = normalize(side);
    x = cross(y, z);
}

bool specularSharpRegion(float k, vec3 axis, vec3 view, vec3 ns, vec3 ng, float eta) {
    float spread2 = (1.0-k) * (1.0+k);
    float horizon = min(dot(axis, ns), dot(axis, ng));
    if (horizon <= 0.0 || horizon*horizon <= 32.0*spread2) return false;
    if (eta <= 1.0) return true;
    float critical = 1.0 - 2.0 / (eta * eta);
    float separation = dot(axis, view) - critical;
    return separation * separation > 128.0 * spread2;
}

vec3 specularSharpCubature(float k, float alpha, vec3 axis, vec3 view,
        vec3 ns, float eta) {
    SpecularIntegralKernel kernel = specularIntegralKernel(alpha, dot(ns, view), eta);
    vec3 x, y;
    specularIntegralFrame(axis, view, x, y);
    // Gauss-Radau in 1-axis.u. The axis and one four-point ring reproduce
    // the full-sphere mean and covariance of the cubic reciprocal closure.
    float t = 1.0 - k;
    float j = 1.0 + k;
    float ratio = (j*j * log(j/t) / (2.0*k) - (1.0+2.0*k)) / (k*k);
    float depth = t * ratio;
    float weight = 1.0 / ratio;
    float radius = sqrt(depth * (2.0-depth));
    float av = dot(axis, view), an = dot(axis, ns);
    vec3 center = vec3(0.5*(1.0+av), an, 1.0);
    vec3 ring = fma(vec3(-depth), vec3(0.5*av, an, 0.0), center);
    vec3 dx = radius * vec3(0.5*dot(x, view), dot(x, ns), 0.0);
    vec3 dy = radius * vec3(0.5*dot(y, view), dot(y, ns), 0.0);
    return (1.0-weight) * specularIntegralNode(kernel, center)
        + 0.25*weight * (specularIntegralNode(kernel, ring+dx)
            + specularIntegralNode(kernel, ring-dx)
            + specularIntegralNode(kernel, ring+dy)
            + specularIntegralNode(kernel, ring-dy));
}

vec3 specularCapTransform(vec3 normal, float s, vec3 axis) {
    return fma(vec3(s), normal, ((1.0-s)*dot(axis, normal))*axis);
}

float specularCapMass(vec3 b, vec3 n, float h) {
    return 0.25 * (1.0-h) * fma(dot(b, n), 1.0+h, 2.0);
}

// The smaller cap has threshold a >= h. Gauss-Bonnet gives the lens area,
// and the boundary integral of y cross dy gives its vector area.
float specularLensMass(vec3 b, vec3 n, vec3 g, float a, float h,
        float cosine, float sine) {
    float r1 = sqrt(max((1.0-a)*(1.0+a), 0.0));
    float r2 = sqrt(max((1.0-h)*(1.0+h), 0.0));
    float q1 = h-a*cosine, q2 = a-h*cosine;
    float high = min(specularCapMass(b, n, a), specularCapMass(b, g, h));
    float low = clamp(1.0 - specularCapMass(b, -n, -a)
        - specularCapMass(b, -g, -h), 0.0, high);
    // Nearly full caps need no angle evaluation. The independent bounds
    // also guard Gauss-Bonnet when nearly coincident boundaries round together.
    if (high-low <= 1e-6) return 0.5*(low+high);
    if (sine < 1e-6 && cosine > 0.0) return high;
    if (q1 >= sine*r1) return low;
    if (q1 <= -sine*r1) {
        return q2 <= -sine*r2 ? low : high;
    }

    float c1 = clamp(q1 / max(sine*r1, 1e-20), -1.0, 1.0);
    float c2 = clamp(q2 / max(sine*r2, 1e-20), -1.0, 1.0);
    float a1 = acos(c1), a2 = acos(c2);
    float turn = acos(clamp((cosine-a*h) / max(r1*r2, 1e-20), -1.0, 1.0));
    float area = 2.0 * (SPECULAR_INTEGRAL_PI - turn - a*a1 - h*a2);
    vec3 d1 = (g-cosine*n) / sine, d2 = (n-cosine*g) / sine;
    vec3 normalMoment = (r1*r1*a1)*n + (r2*r2*a2)*g
        - (a*r1*sqrt((1.0-c1)*(1.0+c1)))*d1
        - (h*r2*sqrt((1.0-c2)*(1.0+c2)))*d2;
    return clamp((area + dot(b, normalMoment)) / (4.0*SPECULAR_INTEGRAL_PI), low, high);
}

const vec2 specularAzimuthGauss[3] = vec2[3](vec2(0.238619186083, 0.233956967285),
    vec2(0.661209386466, 0.180380786525), vec2(0.932469514203, 0.085662246190));

vec4 specularCapRing(SpecularIntegralKernel kernel, vec3 qx, vec3 qy,
        vec3 center, float arc) {
    float fraction = arc / SPECULAR_INTEGRAL_PI;
    // Gauss-Legendre on short arcs and the periodic midpoint rule at 2*pi.
    float periodic = clamp(2.0*fraction-1.0, 0.0, 1.0);
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 3; ++i) {
        vec2 gauss = specularAzimuthGauss[i];
        float theta = arc * mix(gauss.x, (float(i)+0.5)/3.0, periodic);
        float weight = mix(gauss.y, 1.0/6.0, periodic);
        vec3 q = fma(qx, vec3(cos(theta)), center);
        vec3 delta = qy * sin(theta);
        sum += weight * vec4(specularIntegralNode(kernel, q+delta)
            + specularIntegralNode(kernel, q-delta), 2.0*q.z);
    }
    return fraction * sum;
}

vec3 specularExteriorCubature(float k, float alpha, vec3 axis, vec3 view,
        vec3 ns, vec3 ng, float eta) {
    SpecularIntegralKernel kernel = specularIntegralKernel(alpha, dot(ns, view), eta);
    vec3 b = k * axis;
    float s = sqrt((1.0-k)*(1.0+k));
    vec3 n = specularCapTransform(ns, s, axis), g = specularCapTransform(ng, s, axis);
    float nd = dot(b, ns), gd = dot(b, ng);
    float invN = inversesqrt(dot(n, n)), invG = inversesqrt(dot(g, g));
    float nh = clamp(-nd * invN, -1.0, 1.0), gh = clamp(-gd * invG, -1.0, 1.0);
    bool shadingDominates = nh >= gh;
    vec3 z = shadingDominates ? n*invN : g*invG;
    vec3 other = shadingDominates ? g*invG : n*invN;
    float low = max(nh, gh), bound = min(nh, gh);
    float cosine = clamp(dot(z, other), -1.0, 1.0), sine = length(cross(z, other));
    float mass = specularLensMass(b, z, other, low, bound, cosine, sine);
    vec3 qv = 0.5 * (specularCapTransform(view, s, axis) + b);
    vec3 x, y;
    specularIntegralFrame(z, sine < 1e-6 ? qv : other, x, y);
    vec3 qx = vec3(dot(x, qv), dot(x, n), dot(x, b));
    vec3 qy = vec3(dot(y, qv), dot(y, n), dot(y, b));
    vec3 qz = vec3(dot(z, qv), dot(z, n), dot(z, b));
    vec3 offset = vec3(0.5 * (1.0 + dot(b, view)), nd, 1.0);
    // Project the second cap onto z before placing the rings. A thin lens can
    // otherwise lie entirely between both nodes of the first cap's interval.
    float capDepth = cosine * bound;
    float capRadius = sine * sqrt(max((1.0-bound)*(1.0+bound), 0.0));
    float start = -cosine >= bound ? low : max(low, capDepth-capRadius);
    float stop = cosine >= bound ? 1.0 : min(1.0, capDepth+capRadius);
    float span = max(stop-start, 0.0);
    vec4 sum = vec4(0.0);
    for (int j = 0; j < 2; ++j) {
        float t = j == 0 ? 0.211324865405 : 0.788675134595;
        float depth = fma(span, t, start);
        float radial = sqrt(max((1.0-depth)*(1.0+depth), 0.0));
        float hc = clamp((bound-cosine*depth) / max(radial*sine, 1e-20), -1.0, 1.0);
        sum += specularCapRing(kernel, radial*qx, radial*qy, fma(qz, vec3(depth), offset), acos(hc));
    }
    sum *= 0.25 * span;
    // The conditional average reproduces constant kernels using the analytic
    // mass. In tiny lenses, the FP32 area can lose precision by cancellation.
    if (mass >= 1e-5 && sum.w > 0.0) sum.xyz *= mass / sum.w;
    return sum.xyz;
}

vec3 specularHybridCubature(float k, float alpha, vec3 axis, vec3 view,
        vec3 ns, vec3 ng, float eta) {
    if (specularSharpRegion(k, axis, view, ns, ng, eta)) {
        return specularSharpCubature(k, alpha, axis, view, ns, eta);
    }
    if (eta <= 1.0) return specularExteriorCubature(k, alpha, axis, view, ns, ng, eta);
    return ggxQLiCdfResponse(k, alpha, axis, view, ns, ng, eta);
}
