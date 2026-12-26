"""Evaluate the filtered qLi GGX integral against converged sphere quadrature.

Requires NumPy, SciPy and ModernGL with an OpenGL 4.3 compute context.
Example: python -B tools/audit_specular_integral.py --verify-reference --benchmark
The benchmark isolates the decoder. It has no Minecraft frame timings.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import moderngl
import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from shader_compile import ROOT, expand


PI = np.pi
NORMAL = np.array([0.0, 0.0, 1.0])
GOLDEN = np.array([0.0247380949377365656, 0.0170131559905369128,
    0.0570748998795303743, 0.0169136683697002813])
BASELINE = 'ggxQLiCdfResponse'
EXTERIOR = 'specularExteriorCubature'
HYBRID = 'specularHybridCubature'


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def directions(cosine, phi):
    s = np.sqrt(np.maximum(1 - cosine * cosine, 0))
    return np.stack((s * np.cos(phi), s * np.sin(phi), cosine), axis=-1)


def sample_cases(count, group):
    rng = np.random.default_rng(0x5BEC + group)
    v = rng.random(count) if group != 2 else 10**(-5 * rng.random(count))
    view = directions(v, np.zeros(count))
    if group == 0:
        geometry = np.broadcast_to(NORMAL, (count, 3))
    else:
        geometry = directions(np.cos(0.5 * PI * rng.random(count)), rng.uniform(-PI, PI, count))
    if group < 2:
        mirror = view * [-1., -1., 1.]
        other = directions(rng.random(count), rng.uniform(-PI, PI, count))
        mixture = rng.random(count)[:, None]**2
        axis = unit(mirror * (1 - mixture) + other * mixture)
        outside = np.sum(axis * geometry, axis=1) < 0
        axis[outside] = other[outside]
        k = 1 - rng.random(count)**4
        alpha = 10**(-3 * rng.random(count))
    else:
        axis = directions(rng.uniform(-1, 1, count), rng.uniform(-PI, PI, count))
        k = np.where(rng.random(count) < .75, 1 - 10**(-7 * rng.random(count)), rng.random(count))
        alpha = 10**(-4 * rng.random(count))
    k[:count//16] = 0
    k = np.minimum(k, 1 - np.finfo('f4').eps)
    ior = np.where(rng.random(count) < .7, rng.uniform(1.333, 1.5, count), 1 + .7*rng.random(count)**3)
    eta = np.where(rng.random(count) < .75, 1 / ior, ior)
    eta[::8] = 1.0
    return pack_cases(axis, k, view, alpha, geometry, eta)


def pack_cases(axis, k, view, alpha, geometry, eta):
    data = np.zeros((len(axis), 4, 4), dtype='f4')
    data[:, 0, :3], data[:, 0, 3] = axis, k
    data[:, 1, :3], data[:, 1, 3] = view, alpha
    data[:, 2, :3], data[:, 2, 3] = NORMAL, eta
    data[:, 3, :3] = geometry
    return data


def critical_cases():
    # Put the moment on both sides of the TIR onset and sweep its width.
    eta, v, alpha, k, offset, azimuth = np.array(np.meshgrid(
        [1.31, 1.5], [.015, .35], [.001, .02, .8], [.8, .98, .9999, .999999],
        [-1e-3, 0., 1e-3], [0.24, 1.1], indexing='ij')).reshape(6, -1)
    view = directions(v, np.zeros_like(v))
    tangent = np.stack((-v, np.zeros_like(v), np.sqrt(1 - v*v)), -1)
    along = unit(np.cos(azimuth)[:, None] * tangent + np.sin(azimuth)[:, None] * [0., 1., 0.])
    c = 1 - 2 / eta**2 + offset
    axis = c[:, None] * view + np.sqrt(1-c*c)[:, None] * along
    geometry = directions(np.full_like(v, 0.85), np.full_like(v, 1.4))
    return pack_cases(axis, k, view, alpha, geometry, eta)


@lru_cache(None)
def gauss(order):
    return roots_legendre(order)


def frame(z, toward):
    y = np.cross(z, toward)
    if np.linalg.norm(y) < 1e-12:
        y = np.cross(z, np.eye(3)[np.argmin(abs(z))])
    y = unit(y)
    return np.stack((np.cross(y, z), y, z))


def latitude_breaks(cap_normals, cap_thresholds, critical):
    """Cut at circle tangencies, horizon intersections and the Fresnel cusp."""
    left, right = -1., 1.
    cuts = [] if critical is None else [critical]
    for n, h in zip(cap_normals, cap_thresholds):
        r = np.linalg.norm(n[:2])
        if r < 1e-12:
            if n[2] > 0:
                left = max(left, h)
            else:
                right = min(right, -h)
        else:
            d = r * np.sqrt(max((1-h)*(1+h), 0))
            cuts.extend((h*n[2]-d, h*n[2]+d))
    if len(cap_normals) == 2:
        a, b = cap_normals
        edge = np.cross(a, b)
        d2 = edge @ edge
        if d2 > 1e-22:
            h, g = cap_thresholds
            base = (h*np.cross(b, edge) + g*np.cross(edge, a)) / d2
            if base @ base < 1:
                dz = edge[2] * np.sqrt((1-base@base) / d2)
                cuts.extend((base[2]-dz, base[2]+dz))
    if right <= left:
        return []
    return sorted({left, right, *(t for t in cuts if left+1e-14 < t < right-1e-14)})


def azimuth_intervals(cap_normals, cap_thresholds, z, r):
    intervals = [(np.full_like(z, -PI), np.full_like(z, PI))]
    for n, h in zip(cap_normals, cap_thresholds):
        s = np.linalg.norm(n[:2])
        if s < 1e-12:
            continue
        c = (h - n[2]*z) / np.maximum(r*s, 1e-300)
        arc = np.arccos(np.clip(c, -1, 1))
        center = np.arctan2(n[1], n[0])
        clipped = []
        for lo, hi in intervals:
            for shift in (-2*PI, 0., 2*PI):
                a = np.maximum(lo, center+shift-arc)
                b = np.minimum(hi, center+shift+arc)
                a = np.where(c <= -1, lo if shift == 0 else hi, a)
                b = np.where(c <= -1, hi, b)
                if np.any(b > a + 1e-15):
                    clipped.append((a, b))
        intervals = clipped
    return intervals


def response(q, l, d, alpha, v, eta):
    a2 = alpha*alpha
    sv = np.sqrt(a2 + (1-a2)*v*v)
    l = np.maximum(l, 0)
    sl = np.sqrt(a2*d*d + (1-a2)*l*l)
    mask = l*(v+sv) / np.maximum(l*sv+v*sl, 1e-30)
    c2 = np.clip(q/d, 0, 1)
    c = np.sqrt(c2)
    if eta == 1:
        f = np.zeros_like(c)
    else:
        tc = np.sqrt(np.maximum(1-(1-c2)*eta*eta, 0))
        fs = (eta*c-tc)/np.maximum(eta*c+tc, 1e-4)
        fp = (eta*tc-c)/np.maximum(eta*tc+c, 1e-4)
        f = .5*(fs*fs+fp*fp)
    return np.stack((f*mask, (1-c)**5*mask, mask), axis=-1)


def integral(data, lat_order, phi_order, alternate=False):
    """Tensor quadrature on clipped rings, with a separate TIR interval."""
    axis, view, ns, ng = unit(data[:, :3].astype('f8'))
    k, alpha, eta, _ = data[:, 3].astype('f8')
    no_v = ns @ view
    if no_v <= 1e-6:
        return np.zeros(3)
    s = np.sqrt((1-k)*(1+k))
    transform = s*np.eye(3) + (1-s)*np.outer(axis, axis)
    b = k*axis
    n, v = transform@ns, transform@view
    normals = np.stack((n, transform@ng)) if np.linalg.norm(ns-ng) > 1e-14 else n[None, :]
    lengths = np.linalg.norm(normals, axis=1)
    h = (-(np.stack((ns, ng)) @ b)[:len(normals)]) / lengths
    normals = normals / lengths[:, None]
    critical = None
    if eta > 1:
        z_tir = 1 - 2/eta**2
        pole = v - z_tir*b
        critical = (z_tir-view@b)/np.linalg.norm(pole)
        local = frame(unit(pole), axis if alternate else n)
    elif alternate and k > 0:
        local = frame(axis, n)
    else:
        local = frame(normals[np.argmax(h)], v)

    normals = normals @ local.T
    intervals = latitude_breaks(normals, h, critical)
    linear = local @ np.stack((0.5*(v+b), n, b), axis=-1)
    offset = np.array([0.5*(1+view@b), ns@b, 1.])
    zp, zw = gauss(lat_order)
    ap, aw = gauss(phi_order)
    # The vanishing endpoint Jacobian regularizes the TIR square root and
    # the roots at which a latitude touches a cap boundary.
    zc = 0.5*PI*zp
    z_nodes, z_weights = np.sin(zc), 0.5*PI*zw*np.cos(zc)
    shift = 0.5 if alternate else 0.0
    out = np.zeros(3)
    for start, stop in zip(intervals, intervals[1:]):
        width = .5*(stop-start)
        z = np.clip(start + width*(1+z_nodes), -1, 1)
        radial = np.sqrt((1-z)*(1+z))
        for lo, hi in azimuth_intervals(normals, h, z, radial):
            arc = .5*np.maximum(hi-lo, 0)
            if np.all(arc >= PI-1e-13):
                phi = np.broadcast_to(2*PI*(np.arange(phi_order)+shift)/phi_order, (lat_order, phi_order))
                phi_weights = 2*PI/phi_order
            else:
                phi = .5*(hi+lo)[:, None] + arc[:, None]*ap
                phi_weights = arc[:, None]*aw
            y = np.stack((radial[:, None]*np.cos(phi), radial[:, None]*np.sin(phi),
                np.broadcast_to(z[:, None], phi.shape)), axis=-1)
            q, l, d = np.moveaxis(y@linear + offset, -1, 0)
            weights = width*z_weights[:, None]*phi_weights*d/(4*PI)
            out += np.sum(weights[..., None]*response(q, l, d, alpha, no_v, eta), axis=(0, 1))
    return out


def weighted_lens_mass(b, n, g, a, h):
    if a < h:
        n, g, a, h = g, n, h, a
    c, s = np.clip(n@g, -1, 1), np.linalg.norm(np.cross(n, g))
    r1, r2 = np.sqrt(np.maximum([(1-a)*(1+a), (1-h)*(1+h)], 0))
    q1, q2 = h-a*c, a-h*c

    def cap_mass(direction, height):
        return .25*(1-height)*(2+(b@direction)*(1+height))

    mass = cap_mass(n, a)
    if s < 1e-14 and c > 0:
        return mass
    if q1 >= s*r1:
        return 0.
    if q1 <= -s*r1:
        return max(mass + cap_mass(g, h) - 1, 0.) if q2 <= -s*r2 else mass
    c1 = np.clip(q1/(s*r1), -1, 1)
    c2 = np.clip(q2/(s*r2), -1, 1)
    a1, a2 = np.arccos([c1, c2])
    turn = np.arccos(np.clip((c-a*h)/(r1*r2), -1, 1))
    area = 2*(PI-turn-a*a1-h*a2)
    vector_area = (r1*r1*a1)*n + (r2*r2*a2)*g
    vector_area -= a*r1*np.sqrt((1-c1)*(1+c1))*(g-c*n)/s
    vector_area -= h*r2*np.sqrt((1-c2)*(1+c2))*(n-c*g)/s
    return np.clip((area+b@vector_area)/(4*PI), 0, mass)


def smith_integral_1d(data):
    """Integrate cap probabilities over all levels of the unit-Fresnel kernel."""
    axis, view, ns, ng = unit(data[:, :3].astype('f8'))
    k, alpha, _, _ = data[:, 3].astype('f8')
    v = ns@view
    if v <= 1e-6:
        return 0.
    s = np.sqrt((1-k)*(1+k))
    transform = s*np.eye(3) + (1-s)*np.outer(axis, axis)
    b = k*axis
    n, g = transform@ns, transform@ng
    g_length = np.linalg.norm(g)
    h_g = np.clip(-(b@ng)/g_length, -1, 1)
    q_n = b@ns
    t_v = v/np.sqrt(alpha*alpha+(1-alpha*alpha)*v*v)

    def mass(level):
        t = level*t_v/(1+t_v-level)
        no_l = alpha*t/np.sqrt(1-(1-alpha*alpha)*t*t)
        pole = n-no_l*b
        length = np.linalg.norm(pole)
        h_n = np.clip((no_l-q_n)/length, -1, 1)
        return weighted_lens_mass(b, pole/length, g/g_length, h_n, h_g)

    peak = np.clip(axis@ns, 0, 1)
    t_p = peak/np.sqrt(alpha*alpha+(1-alpha*alpha)*peak*peak)
    level = (1+t_v)*t_p/(t_v+t_p)
    return quad(mass, 0, 1, points=[level], epsabs=5e-9, epsrel=1e-8, limit=200)[0]


def sharp_mask(data):
    axis, view, ns, ng = np.moveaxis(data[:, :, :3], 1, 0)
    k, _, eta, _ = data[:, :, 3].T
    s2 = (1-k)*(1+k)
    horizon = np.minimum(np.sum(axis*ns, axis=1), np.sum(axis*ng, axis=1))
    separation = np.sum(axis*view, axis=1) - (1-2/(eta*eta))
    return (horizon > 0) & (horizon*horizon > 32*s2) & ((eta <= 1) | (separation*separation > 128*s2))


class ComputeAudit:
    def __init__(self):
        self.ctx = moderngl.create_standalone_context(require=430)
        source = '#version 430\nuniform sampler3D lut;\n#define QLI_CDF_SAMPLE(p) textureLod(lut,p,0.)\n#define QLI_CDF_ATAN2 atan\n'
        source += expand(ROOT/'shaders/lib/lighting/specular_cdf/response.glsl')
        source += '\n' + Path(__file__).with_name('specular_integral_candidate.glsl').read_text(encoding='utf-8')
        kernel = '''
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Inputs {vec4 p[];} inputs;
layout(std430,binding=1) writeonly buffer Outputs {vec4 r[];} outputs;
uniform int iterations;
void main() {
    uint i = gl_GlobalInvocationID.x*4u;
    if (i >= inputs.p.length()) return;
    vec4 a=inputs.p[i], v=inputs.p[i+1u], n=inputs.p[i+2u], g=inputs.p[i+3u];
    vec3 result = vec3(0.0);
    for (int j = 0; j < iterations; ++j) {
        result += RESPONSE(a.w, min(v.w+0.001*float(j),1.0), a.xyz, v.xyz, n.xyz, g.xyz, n.w);
    }
    outputs.r[i/4u] = vec4(result, 0.0);
}
'''
        names = (BASELINE, EXTERIOR, HYBRID)
        self.programs = {name: self.ctx.compute_shader(source + kernel.replace('RESPONSE', name)) for name in names}
        lut_path = ROOT/'shaders/textures/specular_q_li_cdf_33x33x33.rgba16fraw'
        self.lut = self.ctx.texture3d((33, 33, 33), 4, lut_path.read_bytes(), dtype='f2')
        self.lut.filter = moderngl.LINEAR, moderngl.LINEAR
        self.lut.use(0)

    def bind(self, data):
        src = self.ctx.buffer(data.tobytes())
        dst = self.ctx.buffer(reserve=len(data)*16)
        src.bind_to_storage_buffer(0)
        dst.bind_to_storage_buffer(1)
        return src, dst, (len(data)+63)//64

    def evaluate(self, data):
        src, dst, groups = self.bind(data)
        results = []
        for program in self.programs.values():
            program['iterations'] = 1
            program.run(groups)
            self.ctx.memory_barrier()
            results.append(np.frombuffer(dst.read(), dtype='f4').reshape(-1, 4)[:, :3].copy())
        src.release()
        dst.release()
        return results

    def benchmark(self, data, names, iterations):
        src, dst, groups = self.bind(data)
        programs = [self.programs[name] for name in names]
        for p in programs:
            p['iterations'] = iterations
            for _ in range(3):
                p.run(groups)
                self.ctx.memory_barrier()
        self.ctx.finish()
        times = [[] for _ in names]
        repeats = 5
        for trial in range(13):
            sequence = range(len(names)) if trial%2 == 0 else reversed(range(len(names)))
            for i in sequence:
                with self.ctx.query(time=True) as query:
                    for _ in range(repeats):
                        programs[i].run(groups)
                        self.ctx.memory_barrier()
                self.ctx.finish()
                times[i].append(query.elapsed*1e-6/repeats)
        src.release()
        dst.release()
        return {name: round(float(np.median(t)), 6) for name, t in zip(names, times)}


def errors(label, result, reference):
    diff = result-reference
    values = np.column_stack((abs(diff), abs(diff[:, 1]*.96 + diff[:, 2]*.04)))
    assert np.all(np.isfinite(values)), label
    summary = np.quantile(values, [0.5, 0.95, 0.99, 1], axis=0)
    print(f'{label}, n={len(diff)}\n{np.array2string(summary, precision=6)}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=1024, help='random inputs per group')
    parser.add_argument('--order', type=int, default=160, help='reference order per smooth interval')
    parser.add_argument('--verify-reference', action='store_true', help='repeat with a rotated frame and double order')
    parser.add_argument('--benchmark', action='store_true', help='time batched decoder executions on the GPU')
    args = parser.parse_args()
    if args.count <= 0 or args.order <= 0:
        parser.error('count and order must be positive')

    # Input rounding matches the GLSL path, so these rational-parameter
    # Mathematica anchors carry a tolerance for conversion to float32.
    axial = np.vstack((np.tile(NORMAL, (3, 1)), [3/5, 0, 4/5]))
    anchors = pack_cases(axial, [.4, .9999, 0., .99], np.tile(NORMAL, (4, 1)),
        [.8, .3, .2, .3], np.tile(NORMAL, (4, 1)), [2/3, 10/13, 1.5, 10/13])
    np.testing.assert_allclose([integral(d, args.order, args.order)[0] for d in anchors], GOLDEN,
        rtol=1e-6, atol=7e-8)

    gpu = ComputeAudit()
    print(gpu.ctx.info['GL_RENDERER'], gpu.ctx.info['GL_VERSION'])
    print('Absolute error normalized by total incident energy. Rows p50, p95, p99, max.')
    print('Columns dielectric, Schlick edge, unit Fresnel, Schlick at F0=0.04.')
    groups = [(name, sample_cases(args.count, i)) for i, name in enumerate(('aligned', 'mapped', 'grazing'))]
    groups.append(('critical', critical_cases()))
    for name, data in groups:
        print(f'\n{name}', flush=True)
        ref = np.array([integral(d, args.order, args.order) for d in data])
        if args.verify_reference:
            alt = np.array([integral(d, 2*args.order, 2*args.order, alternate=True) for d in data])
            print('Reference difference max:', np.max(abs(alt-ref), axis=0), flush=True)
            ref = alt
            picks = np.linspace(0, len(data)-1, min(len(data), 24), dtype=int)
            smith = np.array([smith_integral_1d(data[i]) for i in picks])
            print('Smith one-dimensional vs. sphere quadrature max:', np.max(abs(smith-ref[picks, 2])), flush=True)
        fine = np.array([integral(d, 6, 12) for d in data])
        old, exterior, hybrid = gpu.evaluate(data)
        errors('existing', old, ref)
        errors('split cap quadrature', fine, ref)
        errors('hybrid', hybrid, ref)
        sharp, outside = sharp_mask(data), data[:, 2, 3] <= 1.0
        if np.any(sharp):
            errors('sharp region existing', old[sharp], ref[sharp])
            errors('sharp region five points', hybrid[sharp], ref[sharp])
        if np.any(outside):
            errors('exterior existing', old[outside], ref[outside])
            errors('exterior twelve points', exterior[outside], ref[outside])

    if args.benchmark:
        print('\nGPU timer medians in ms, 65536 shader invocations per dispatch.')
        big = sample_cases(65536, 1)
        sharp = sharp_mask(big)
        outside = big[:, 2, 3] <= 1
        tiled = big[np.argsort(2*sharp.astype(int) + outside, kind='stable')]
        workloads = [('sharp', np.resize(big[sharp], big.shape), (BASELINE, HYBRID)),
            ('exterior', np.resize(big[outside], big.shape), (BASELINE, EXTERIOR)),
            ('mixed', big, (BASELINE, HYBRID)), ('grouped', tiled, (BASELINE, HYBRID))]
        for label, data, kernels in workloads:
            for iterations in (1, 24):
                print(f'{label}, {iterations} evaluation(s): {gpu.benchmark(data, kernels, iterations)}', flush=True)


if __name__ == '__main__':
    main()
