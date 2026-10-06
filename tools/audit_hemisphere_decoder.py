"""Execute production GLSL on the GPU against independent density quadrature.

Requires numpy, scipy and moderngl. This does not run Minecraft/Vulkanite or
measure game frame time. Outputs stay under temp/hemisphere_decoder/.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import moderngl
import numpy as np
from scipy.integrate import quad

from shader_compile import ROOT, expand


def unit(vector):
    return vector / np.linalg.norm(vector)


def reference(mean, ng, ns):
    """Integrate density about its own axis, with exact visible-ring integrals.

    This uses solid-angle quadrature, not the decoder's boundary reduction.
    Normals are normalized from the same FP32 inputs used by the GPU.
    """
    ng, ns = unit(ng), unit(ns)
    b = float(mean @ ng)
    if np.linalg.norm(np.cross(ng, ns)) < 1e-5:
        return b if ng @ ns > 0 else 0.0
    tangent = mean - b * ng
    d = math.sqrt(1 - float(tangent @ tangent))
    potential = tangent + (2 * d - d * d / b) * ng
    prefactor = d**3 * (d - b)**2 / (math.pi * b)
    magnitude = float(np.linalg.norm(potential))
    axis = potential / magnitude if magnitude > 1e-12 else ng
    cg = float(np.clip(axis @ ng, -1, 1))
    cs = float(np.clip(axis @ ns, -1, 1))
    gs = float(np.clip(ng @ ns, -1, 1))
    sg, ss = float(np.linalg.norm(np.cross(axis, ng))), float(np.linalg.norm(np.cross(axis, ns)))
    g_perp, s_perp = ng-cg*axis, ns-cs*axis
    gamma = math.atan2(float(np.linalg.norm(np.cross(g_perp, s_perp))),
                       float(g_perp@s_perp)) if sg*ss > 1e-14 else 0.0

    def halfwidth(a, h):
        if a >= h:
            return math.pi
        if a <= -h:
            return 0.0
        return math.acos(np.clip(-a / h, -1, 1))

    def integrand(theta):
        z, radial = math.sin(theta), math.cos(theta)
        hg = halfwidth(cg*z, sg*radial)
        hs = halfwidth(cs*z, ss*radial)
        value = 0.0
        for shift in (-2*math.pi, 0.0, 2*math.pi):
            lo, hi = max(-hg, gamma-hs+shift), min(hg, gamma+hs+shift)
            if hi > lo:
                value += cs*z*(hi-lo) + ss*radial*(
                    math.sin(hi-gamma) - math.sin(lo-gamma))
        denominator = 1 - magnitude*z
        if denominator <= 0:
            raise ArithmeticError('quadrature left the positive support')
        return prefactor * max(value, 0.0) * radial / denominator**3

    # Split at both horizon tangencies and their intersection along the axis.
    crossing = abs(float(axis @ unit(np.cross(ng, ns))))
    low, high = (-sg, 1.0) if cg >= 0 else (-1.0, sg)
    points = sorted(set(math.asin(np.clip(x, low, high))
                        for x in (low, high, -sg, sg, -ss, ss,
                                  -crossing, crossing)))
    result = 0.0
    for a, b in zip(points, points[1:]):
        if b-a <= 1e-14:
            continue
        half, middle = .5*(b-a), .5*(b+a)
        # Vanishing endpoint Jacobians smooth horizon-tangency square roots.
        def clustered(x):
            angle = math.pi*x/2
            return integrand(middle+half*math.sin(angle))*half*math.pi/2*math.cos(angle)
        result += quad(clustered, -1, 1, epsabs=1e-10, epsrel=1e-9, limit=250)[0]
    return float(result)


def horizon_reference(tangent, ng, ns):
    """Independent circular quadrature of the hemisphere's weak limit."""
    ns_t = ns-float(ns@ng)*ng
    sine = float(np.linalg.norm(ns_t))
    if sine < 1e-12:
        return 0.0
    query = ns_t/sine
    side = np.cross(ng, query)
    a, z = float(tangent@query), float(tangent@side)
    d = math.sqrt(max(1-float(tangent@tangent), 0))
    def integrand(phi):
        q = 1-a*math.cos(phi)-z*math.sin(phi)
        return sine*math.cos(phi)*d**3/(2*math.pi*q*q)
    return quad(integrand, -math.pi/2, math.pi/2, epsabs=1e-11,
                epsrel=1e-10, limit=200)[0]


def cases():
    rng = np.random.default_rng(20261005)
    states = []
    for tangent in (0.0, 0.3, 0.8, 0.97):
        d = math.sqrt(1 - tangent*tangent)
        for fraction in (.001, .005, .015, .15, 1/3-1e-5, 1/3,
                         1/3+1e-5, .5, .8, .98, .999):
            for beta, phi in ((0, 0), (1e-4, 0), (.1, .4), (.7, 0),
                              (.7, math.pi/2), (math.pi/2, .7),
                              (2.4, 1.5), (math.pi, 0)):
                ns = [math.sin(beta)*math.cos(phi), math.sin(beta)*math.sin(phi),
                      math.cos(beta)]
                states.append(([tangent, 0, d*fraction], [0, 0, 1], ns))
    for _ in range(384):
        tangent = rng.uniform(0, .98)
        fraction = rng.uniform(.015, .98)
        if rng.random() < .4:
            fraction = 1 / (2 + rng.uniform(.94, 1.06))
        beta, phi = rng.uniform(.005, math.pi-.005), rng.uniform(-math.pi, math.pi)
        states.append(([tangent, 0, math.sqrt(1-tangent*tangent)*fraction],
                       [0, 0, 1], [math.sin(beta)*math.cos(phi),
                                  math.sin(beta)*math.sin(phi), math.cos(beta)]))
    # Covariance under rotation, including mapped normals close to Ng.
    for _ in range(96):
        ng = unit(rng.normal(size=3))
        tangent = unit(np.cross(ng, [0, 0, 1] if abs(ng[2]) < .9 else [1, 0, 0]))
        side = np.cross(ng, tangent)
        t, fraction = rng.uniform(0, .8), rng.uniform(.05, .95)
        mean = t*tangent + math.sqrt(1-t*t)*fraction*ng
        beta, phi = rng.uniform(.01, 2.8), rng.uniform(-math.pi, math.pi)
        ns = math.cos(beta)*ng + math.sin(beta)*(
            math.cos(phi)*tangent + math.sin(phi)*side)
        states.append((mean, ng, ns))
    # Decode actual FP16 packets, rather than only full-precision moments.
    for mean, ng, ns in states[352:416]:
        states.append((np.asarray(mean).astype('f2').astype('f4'), ng, ns))
    for mean in ([0, 0, 0], [.2, 0, -.1], [.3, 0, 1e-5],
                 [0, 0, 1], [.5, 0, 1], [.6, 0, .7999]):
        states.append((mean, [0, 0, 1], unit(np.array([.4, .2, .8]))))
    inputs = np.zeros((len(states)+1, 3, 4), dtype='f4')
    for i, (mean, ng, ns) in enumerate(states):
        inputs[i, 0, :3], inputs[i, 0, 3] = mean, 1
        inputs[i, 1, :3], inputs[i, 2, :3] = ng, ns
    inputs[-1, 1, :3] = inputs[-1, 2, :3] = [0, 0, 1]
    extra = []
    for energy in (6e-8, 5e-7, 1e-5, .01, 4096):
        for mean in ([.2, 0, .4], [0, 0, 0]):
            state = np.zeros((3, 4), dtype='f4')
            state[0] = np.r_[mean, 1]*energy
            state[1, :3], state[2, :3] = [0, 0, 1], unit(np.array([.4, .2, .8]))
            extra.append(state)
    inputs = np.concatenate([inputs, np.asarray(extra, dtype='f4')])
    edges = []
    for t in (0.0, .3, .8, .97):
        d = math.sqrt(1-t*t)
        for fraction in (-.005, -.0002, 0, 1e-6, .00005, .000099,
                         .000101, .000499, .000501, .001,
                         .001499, .001501, .001999, .002001, .005):
            for beta, phi in ((0, 0), (1e-4, 0), (.7, 0), (.7, math.pi/2),
                              (math.pi/2, .7), (2.4, 1.5)):
                state = np.zeros((3, 4), dtype='f4')
                state[0] = [t, 0, fraction*d, 1]
                state[1, :3] = [0, 0, 1]
                state[2, :3] = [math.sin(beta)*math.cos(phi),
                               math.sin(beta)*math.sin(phi), math.cos(beta)]
                edges.append(state)
    inputs = np.concatenate([inputs, np.asarray(edges, dtype='f4')])
    return inputs


def shader_source():
    composite = (ROOT/'shaders/post/composite_lighting.glsl').read_text(encoding='utf-8-sig')
    begin = composite.index('vec3 projectDiffuseLighting(')
    end = composite.index('#include "/post/resolve_refraction.glsl"', begin)
    source = '#version 430 core\n#define MC_GL_NV_gpu_shader5 1\n'
    source += expand(ROOT/'shaders/lib/lighting/maxent_encode.glsl') + '\n'
    source += expand(ROOT/'shaders/lib/lighting/eon.glsl') + '\n'
    source += 'bool useHemisphereDiffuseDecoder() { return true; }\n'
    source += composite[begin:end]
    source += r'''
layout(local_size_x=64) in;
struct InputState {vec4 moment; vec4 geometric; vec4 shading;};
struct OutputState {vec4 scalar; vec4 lambert; vec4 rough;};
layout(std430,binding=0) readonly buffer Inputs {InputState inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {OutputState outputs[];};
uniform uint caseCount;
void main() {
    uint i=gl_GlobalInvocationID.x;
    if (i>=caseCount) return;
    vec4 moment=inputs[i].moment;
    vec3 ng=normalize(inputs[i].geometric.xyz);
    vec3 ns=normalize(inputs[i].shading.xyz);
    float omega=moment.w;
    vec3 mean=omega>0.0 ? moment.xyz/omega : vec3(0.0);
    float height=dot(mean,ng);
    vec3 tangent=mean-height*ng;
    float horizonScale=sqrt(max(1.0-dot(tangent,tangent),1e-12));
    bool valid=omega>0.0 && height>=.0009*horizonScale && length(mean)<1.0;
    float core=valid ? hemisphere_g4_cosine_response(mean,ng,ns) : -1.0;
    float decoded=maxent_hemisphere_irradiance(moment,ng,ns);
    float sphere=omega>0.0 ? omega*maxent_irradiance(vec4(mean,1.0),ns) : 0.0;
    outputs[i].scalar=vec4(core,decoded,sphere,valid?1.0:0.0);
    MaxEntEncoding encoded; encoded.maxEntY=moment; encoded.CoCg=vec2(0.0);
    outputs[i].lambert=vec4(projectDiffuseLighting(encoded,ns,ng,-ns,0.0,
        vec3(.2,.5,.8)),0.0);
    outputs[i].rough=vec4(projectDiffuseLighting(encoded,ns,ng,-ns,.64,
        vec3(.2,.5,.8)),0.0);
}
'''
    return source


def sampling_audit(ctx, folder):
    guiding = (ROOT/'shaders/lib/rt/raytrace/guiding.glsl').read_text(encoding='utf-8-sig')
    begin = guiding.index('vec3 sampleDiffuseWithGuide(')
    end = guiding.index('\n#endif //', begin)
    source = '#version 430 core\n#define MC_GL_NV_gpu_shader5 1\n'
    source += expand(ROOT/'shaders/lib/lighting/maxent.glsl')+'\n'
    source += '''
struct GuideInfo {vec3 axis; float kappa; float prob;};
float strategyRandom;
float auditGetRandom() {return strategyRandom;}
#define getRandom auditGetRandom
'''+guiding[begin:end]+'''
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Inputs {vec4 inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {vec4 outputs[];};
void main() {
    uint i=gl_GlobalInvocationID.x;
    vec4 sampleState=inputs[i];
    strategyRandom=sampleState.z;
    GuideInfo guide; guide.axis=vec3(.6,0,.8); guide.kappa=.7;
    guide.prob=sampleState.w;
    vec3 ng=vec3(0,0,1), ns=vec3(.984807753,0,.173648178);
    vec3 directionA,directionB;float weightA,weightB,pdfA,pdfB;
    sampleDiffuseWithGuide(ng,ng,vec3(0),guide,sampleState.xy,
        directionA,weightA,pdfA);
    sampleDiffuseWithGuide(ng,ns,vec3(0),guide,sampleState.xy,
        directionB,weightB,pdfB);
    outputs[3u*i]=vec4(directionA,1)*2*PI*weightA;
    outputs[3u*i+1u]=vec4(directionB,1)*2*PI*weightB;
    outputs[3u*i+2u]=vec4(pdfA,pdfB,dot(directionB,ns),weightB);
}
'''
    (folder/'sampling.comp').write_text(source, encoding='utf-8')
    program = ctx.compute_shader(source)
    per_stratum = 32768
    rng = np.random.default_rng(0x48535048)
    inputs = rng.random((3*per_stratum, 4)).astype('f4')
    inputs[:, 3] = np.repeat([0, .5, .75], per_stratum)
    input_buffer = ctx.buffer(inputs.tobytes())
    output_buffer = ctx.buffer(reserve=len(inputs)*3*16)
    input_buffer.bind_to_storage_buffer(0)
    output_buffer.bind_to_storage_buffer(1)
    program.run(len(inputs)//64)
    ctx.memory_barrier()
    actual = np.frombuffer(output_buffer.read(), dtype='f4').reshape(-1, 3, 4).astype('f8')
    assert np.isfinite(actual).all()
    assert np.array_equal(actual[:, 0], actual[:, 1]), 'incident estimator depends on mapped normal'
    assert np.array_equal(actual[:, 2, 0], actual[:, 2, 1]), 'mapped normal changes proposal PDF'
    target = np.array([0, 0, math.pi, 2*math.pi])
    report = {'cases': len(inputs), 'mapped_normal_invariance_max_error': 0.0,
              'uniform_incident_target': target.tolist(), 'strata': []}
    for j, probability in enumerate([0, .5, .75]):
        subset = actual[j*per_stratum:(j+1)*per_stratum]
        measured = subset[:, 0].mean(axis=0)
        standard_error = subset[:, 0].std(axis=0)/math.sqrt(per_stratum)
        assert np.all(np.abs(measured-target) < 6*standard_error+2e-5)
        accepted_back_shading = int(np.sum((subset[:, 2, 2] < 0) & (subset[:, 2, 3] > 0)))
        assert accepted_back_shading > per_stratum//10, 'shading back hemisphere was discarded'
        report['strata'].append({'guide_probability': probability,
                                'measured_moments': measured.tolist(),
                                'standard_error': standard_error.tolist(),
                                'accepted_shading_back_hemisphere': accepted_back_shading})
    return report


def continuity_audit(ctx, program, folder):
    # Simulate a history estimator crossing the former b=1e-4 fallback,
    # including mapped normals. Every evaluation uses the production decoder.
    heights = np.linspace(-.0002, .002, 1025, dtype='f4')
    inputs = np.zeros((3*len(heights), 3, 4), dtype='f4')
    for j, (beta, phi) in enumerate(((0, 0), (.7, 0), (math.pi/2, .7))):
        subset = inputs[j*len(heights):(j+1)*len(heights)]
        subset[:, 0, 0], subset[:, 0, 2], subset[:, 0, 3] = .8, heights, 1
        subset[:, 1, 2] = 1
        subset[:, 2, :3] = [math.sin(beta)*math.cos(phi),
                            math.sin(beta)*math.sin(phi), math.cos(beta)]
    input_buffer = ctx.buffer(inputs.tobytes())
    output_buffer = ctx.buffer(reserve=inputs.nbytes)
    input_buffer.bind_to_storage_buffer(0)
    output_buffer.bind_to_storage_buffer(1)
    program['caseCount'].value = len(inputs)
    program.run((len(inputs)+63)//64)
    ctx.memory_barrier()
    actual = np.frombuffer(output_buffer.read(), dtype='f4').reshape(3, len(heights), 3, 4)
    assert np.isfinite(actual).all()
    responses = actual[:, :, 0, 1].astype('f8')
    steps = np.max(np.abs(np.diff(responses, axis=1)), axis=1)
    aligned_error = float(np.max(np.abs(responses[0]-np.maximum(heights, 0))))
    assert aligned_error < 2e-7
    assert float(steps.max()) < 3e-4, 'large temporal response step survived'
    np.savez(folder/'history_boundary_sweep.npz', inputs=inputs, actual=actual)
    return {'cases': len(inputs), 'height_range': [float(heights[0]), float(heights[-1])],
            'max_adjacent_response_steps': steps.tolist(),
            'aligned_first_moment_max_error': aligned_error,
            'former_fallback_step': 0.149949,
            'scope': 'synthetic history-state sweep; no recorded Minecraft frame sequence'}


def main():
    folder = ROOT/'temp/hemisphere_decoder'
    folder.mkdir(parents=True, exist_ok=True)
    inputs = cases()
    source = shader_source()
    (folder/'audit.comp').write_text(source, encoding='utf-8')
    ctx = moderngl.create_standalone_context(require=430)
    program = ctx.compute_shader(source)
    program['caseCount'].value = len(inputs)
    texture_path = ROOT/'shaders/textures/eon_kappa_49x33x196.rgba16fraw'
    texture = ctx.texture3d((49, 33, 196), 4, texture_path.read_bytes(), dtype='f2')
    texture.filter = (moderngl.LINEAR, moderngl.LINEAR)
    texture.repeat_x = texture.repeat_y = texture.repeat_z = False
    texture.use(0)
    program['aabEonKappaLut'].value = 0
    input_buffer = ctx.buffer(inputs.tobytes())
    output_buffer = ctx.buffer(reserve=inputs.nbytes)
    input_buffer.bind_to_storage_buffer(0)
    output_buffer.bind_to_storage_buffer(1)
    program.run((len(inputs)+63)//64)
    ctx.memory_barrier()
    actual = np.frombuffer(output_buffer.read(), dtype='f4').reshape(-1, 3, 4).astype('f8')
    assert np.isfinite(actual).all(), 'nonfinite decoder output'
    expected = np.full(len(inputs), -1.0)
    wrapped = np.zeros(len(inputs))
    interior = np.zeros(len(inputs), dtype=bool)
    wrapper_interior = np.zeros(len(inputs), dtype=bool)
    horizon_cases = 0
    for i, state in enumerate(inputs.astype('f8')):
        mean, omega = state[0, :3], state[0, 3]
        ng, ns = unit(state[1, :3]), unit(state[2, :3])
        if omega <= 0:
            continue
        mean = mean / omega
        b, magnitude = float(mean @ ng), float(np.linalg.norm(mean))
        if actual[i, 0, 3] > .5:
            expected[i] = reference(mean, ng, ns)
            tangent = mean-b*ng
            interior[i] = b/math.sqrt(max(1-float(tangent@tangent), 1e-12)) >= .003
        tangent = mean-b*ng
        b = max(b, 0.0)
        projected = tangent+b*ng
        magnitude = float(np.linalg.norm(projected))
        if magnitude >= 1-2e-3:
            wrapped[i] = omega*max(float(projected@ns)/magnitude, 0)
            wrapper_interior[i] = True
        elif b == 0:
            wrapped[i] = omega*horizon_reference(tangent, ng, ns)
            horizon_cases += 1
        else:
            wrapped[i] = omega*reference(projected, ng, ns)
            wrapper_interior[i] = b/math.sqrt(1-float(tangent@tangent)) >= .002
    valid = expected >= 0
    errors = np.abs(actual[:, 0, 0] - expected)
    energy_scale = np.maximum(inputs[:, 0, 3].astype('f8'), 1e-30)
    wrapper_errors = np.abs(actual[:, 0, 1] - wrapped)/energy_scale
    lambert_reference = wrapped[:, None]*np.array([.2, .5, .8])[None, :]/math.pi
    lambert_errors = np.abs(actual[:, 1, :3] - lambert_reference)/energy_scale[:, None]
    scaled_material = (actual[903:913, 1:, :3]/energy_scale[903:913, None, None]).reshape(5, 2, 2, 3)
    scale_error = float(np.max(np.abs(scaled_material-scaled_material[0:1])))
    assert scale_error < 1e-5, 'material response is not homogeneous in incident energy'
    worst = np.argsort(np.where(valid, errors, -1))[-8:][::-1]
    report = {
        'gpu': ctx.info['GL_RENDERER'], 'driver': ctx.info['GL_VERSION'],
        'cases': len(inputs), 'valid_quadrature_cases': int(valid.sum()),
        'interior_max_absolute_error': float(errors[interior].max()),
        'horizon_tail_max_absolute_error': float(errors[valid & ~interior].max()),
        'wrapper_max_unit_energy_error': float(wrapper_errors.max()),
        'wrapper_interior_max_unit_energy_error': float(wrapper_errors[wrapper_interior].max()),
        'horizon_limit_cases': horizon_cases,
        'lambert_max_unit_energy_error': float(lambert_errors.max()),
        'energy_homogeneity_max_error': scale_error,
        'tested_incident_energies': [6e-8, 5e-7, 1e-5, .01, 4096],
        'interior_tolerance': 8e-5, 'horizon_tail_tolerance': 3e-4,
        'wrapper_asymptotic_tolerance': 1e-3,
        'shader_sha256': hashlib.sha256((ROOT/'shaders/lib/lighting/hemisphere_g4.glsl').read_bytes()).hexdigest(),
        'worst_cases': [{'index': int(i), 'mean': inputs[i, 0, :3].tolist(),
                         'actual': float(actual[i, 0, 0]),
                         'reference': float(expected[i]), 'error': float(errors[i])} for i in worst],
        'scope': 'production GLSL on OpenGL GPU; no Minecraft/Vulkanite frame execution',
        'eon_scope': 'hemisphere cosine with a narrow horizon asymptotic adapter and existing spherical roughness-factor approximation',
    }
    report['history_boundary_sweep'] = continuity_audit(ctx, program, folder)
    report['incident_sampling'] = sampling_audit(ctx, folder)
    np.savez(folder/'outputs.npz', inputs=inputs, actual=actual, reference=expected,
             wrapper_reference=wrapped)
    (folder/'report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    assert errors[interior].max() < report['interior_tolerance'], report
    assert errors[valid & ~interior].max() < report['horizon_tail_tolerance'], report
    assert wrapper_errors[wrapper_interior].max() < report['horizon_tail_tolerance'], report
    # Only the thin-horizon adapter uses a finite-height asymptotic blend.
    assert wrapper_errors.max() < report['wrapper_asymptotic_tolerance'], report
    assert lambert_errors.max() < report['wrapper_asymptotic_tolerance'], report
    assert np.all((actual[valid, 0, 0] >= 0) & (actual[valid, 0, 0] <= 1))
    assert np.all(actual[:, 1:, :3] >= 0), 'negative material response'


if __name__ == '__main__':
    main()
