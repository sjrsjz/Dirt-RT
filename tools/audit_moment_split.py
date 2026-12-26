"""Run the production split denoiser on a hidden, untimed OpenGL fixture."""

import argparse
import ctypes
import json
import os
import re
import struct

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, compute_group_size, frame_state, gl_source, tiled_indices, write_frame_camera


FIXTURE = '''#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/history/diffuse_reprojection.glsl"
uniform float energy;
uniform float surfaceMotionValid;
uniform int mirrorImpulse;
uniform float cameraAdvance;
uniform int zoomReflection;

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(p, resolution_global))) return;
    vec3 ray = reconstructPrimaryRay(p);
    vec3 normal = vec3(0, 0, 1);
    float r = mirrorImpulse != 0 || zoomReflection >= 2 ? 0.0
        : (zoomReflection == 1 ? 0.75 : (frame_id == 12 ? 0.5 : 0.25));
    bool sky = all(lessThan(p, uvec2(4))) || all(equal(p, uvec2(5, 4)));
    bool singleDonorBlock = frame_id == 1 && p.x >= 20u && p.x < 24u && p.y < 4u;
    bool diffuseSky = sky || all(equal(p, uvec2(4)))
        || (singleDonorBlock && any(notEqual(p, uvec2(21, 1))));
    float specularDistance = (2.0 - cameraAdvance) / -ray.z;
    bool halfWeightTap = frame_id == 1 && p.x == 12u && p.y < 4u;
    float diffuseZ = halfWeightTap ? 3.0 / (1.0 - 0.003 * log(2.0)) : 3.0;
    float diffuseDistance = (diffuseZ - cameraAdvance) / -ray.z;
    writePrimaryGeometry(p, normal, r * r, 0, normal, sky ? -1.0 : specularDistance);
    writeSurfaceMotion(p, vec3(0.0), surfaceMotionValid);
    if (diffuseSky) {
        writeDiffuseSurfaceInvalid(p);
        writeDiffuseLightRTSky(p);
        invalidatePreparedDiffuseHistory(p, uint(frame_id));
    } else {
        writeDiffuseSurface(p, normal, diffuseDistance);
        float diffuseEnergy = halfWeightTap ? 2.0 * energy : energy;
        writeDiffuseLightRT(p, MaxEntEncoding(vec4(0, 0, 0.5, 1) * diffuseEnergy,
            vec2(0.125, -0.0625) * diffuseEnergy), diffuseEnergy);
        mat3 currentRays = mat3(rtInverseViewProjection[0].xyz,
            rtInverseViewProjection[1].xyz, rtInverseViewProjection[3].xyz);
        prepareDiffuseDenoisedSurfaceReprojection(p, ray * diffuseDistance,
            normal, camPos - prevRaytracingCamPos, surfaceMotionValid, uint(frame_id),
            rtPrevViewProjection, currentRays, vec2(resolution_global));
    }
    float reflectEnergy = sky ? 0.0 : 2.0 * energy;
    if (mirrorImpulse != 0)
        reflectEnergy = all(equal(p, resolution_global / 2u)) ? 128.0 : 0.0;
    if (frame_id == 10 && all(equal(p, uvec2(7)))) {
        reflectEnergy *= 8.0;
        writeSurfaceMotion(p, vec3(0.0), 0.0);
    }
    float directionMoment = frame_id == 10 && p.x >= resolution_global.x / 2u ? 0.25 : 0.5;
    float hit = zoomReflection == 3 ? 65504.0 : (zoomReflection > 0 ? 0.5 / -ray.z : 0.5);
    writeReflMaxEntSample(p, SpecularMaxEnt(vec4(0, 0, directionMoment, 1) * reflectEnergy,
        vec2(0.125, -0.0625) * reflectEnergy), specularEncodeInvHit(hit), vec3(0.0, 0.0, 1.0), 0u);
}
'''


CONFIDENCE_FIXTURE = '''
#define MOMENT_LEVEL 1
#include "/lib/constants.glsl"
#include "/denoiser/core/geometry.glsl"
#include "/denoiser/core/state.glsl"
layout(local_size_x = 1) in;
layout(std430, binding = 0) writeonly buffer ConfidenceResult { vec4 result[12]; };

uvec4 momentLoadGuide(ivec2 p) {
#if MOMENT_PROBE
    return momentPackProbeGuide(p, 4 * p, 4.0, 1.0, 0u);
#else
    return uvec4(floatBitsToUint(4.0), 0u, momentPackRoughness(0.5, 0.0), 0u);
#endif
}

uvec4 momentLoadSignal(ivec2 p) {
    uint test = gl_GlobalInvocationID.x % 4u;
    float y = 1.0 + float(p.x);
    float q = test < 2u ? (p.x == 0 ? 0.125 : 1.0) : (test == 2u ? 0.125 : 1.0);
    float m = p.x == 0 ? 0.25 : -0.75;
    return momentPack(MomentState(vec4(m, 0.0, 0.0, y), vec2(0.0), sqrt(1.0 + y * y), q));
}

#include "/denoiser/core/spatial.glsl"

void main() {
    uint test = gl_GlobalInvocationID.x;
    ivec2 p = ivec2(int(test & 1u), 0);
    ivec2 offset = ivec2(1 - 2 * p.x, 0);
    MomentState center = momentRead(momentLoadSignal(p));
    MomentState neighbor = momentRead(momentLoadSignal(p + offset));
    MomentSpatialGuide guide;
    guide.plane = vec3(0.25, 0.0, 0.0);
    guide.representative = p * (MOMENT_PROBE != 0 ? 4 : 1);
#if MOMENT_SPECULAR && !MOMENT_PROBE
    guide.axis = decodeNormalU(0u);
    guide.roughness = 0.5;
    guide.sharpness = 15.0;
#endif
    MomentSpatialSum sum = MomentSpatialSum(vec4(0.0), vec2(0.0), 0.0, 0.0, 0.0, 0.0);
    vec2 gate = test < 4u ? vec2(0.5, 0.0) : (test < 8u ? vec2(0.0, 0.5) : vec2(0.0));
    MomentTapPair pair = MomentTapPair(vec2(offset), gate, 0.5, 0.0);
    momentSpatialTap(sum, center, guide, p + offset, ivec2(2, 1), pair);
    result[test] = vec4(sum.mass, momentSpatialPopulation(center, neighbor), center.q);
}
'''


def check_spatial_confidence(ctx, report_dir):
    cases = ('64_from_1_spp', '1_from_64_spp', '64_from_64_spp', '1_from_1_spp')
    # Independent reference in sample-count form. The first two cases exchange
    # receiver and donor, so the pooled population must remain unchanged.
    count_a = np.array([64., 1., 64., 1.])
    count_b = np.array([1., 64., 64., 1.])
    first = np.array([0, 1, 0, 1])
    q = 1. / np.sqrt(count_a)
    data = np.array([[1., 0.25, np.sqrt(2.)], [2., -0.75, np.sqrt(5.)]], dtype='f2').astype('f8')
    data[:, 2] **= 2
    weights = {}
    for probe, scale in enumerate(('full', 'probe')):
        model = (ROOT/f'shaders/denoiser/models/spatial_{scale}_model.glsl').read_text(encoding='utf-8')
        prior = float(re.search(r'momentSpatialPrior = ([^;]+);', model)[1])
        m_scale = re.search(r'MOMENT_LEVEL == 1[\s\S]*?momentSpatialDonorScale = ([^;]+);', model)
        donor_scale = float(m_scale[1]) if m_scale else 1.0
        eff_b = count_b / donor_scale
        total = count_a + eff_b
        mu, m, second = ((count_a[:, None]*data[first] + eff_b[:, None]*data[1-first]) / total[:, None]).T
        vy = (1. - 1./total)*np.maximum(second-mu**2, 0.) + (prior*mu)**2 / total
        vm = np.maximum(vy + mu**2 - m**2, 0.)
        variance = 2. * q**2 * np.stack([vy, vm])
        residual = (0.5 / np.sqrt(variance)).astype('f2').astype('f4')
        squared = (residual * residual).astype('f2').astype('f4')
        expected = 0.5 * np.exp(-squared)
        expected = np.where(expected >= 2**-14, expected.astype('f2'), expected)
        conf_scale = count_b if not probe else np.ones_like(count_a)
        expected = expected * conf_scale
        expected_ungated = 0.5 * conf_scale
        for specular, channel in enumerate(('diffuse', 'specular')):
            variant = f'{scale}_{channel}'
            fixture = report_dir / f'confidence_{variant}.csh'
            prefix = f'#define MOMENT_PROBE {probe}\n#define MOMENT_SPECULAR {specular}\n'
            fixture.write_text(prefix + CONFIDENCE_FIXTURE, encoding='utf-8')
            shader = ctx.compute_shader(gl_source(ROOT / 'shaders', fixture))
            buffer = ctx.buffer(reserve=12 * 16)
            buffer.bind_to_storage_buffer(0)
            shader.run(12)
            ctx.memory_barrier()
            result = np.frombuffer(buffer.read(), '<f4').reshape(3, 4, 4)
            np.testing.assert_array_equal(result[0, :, 3], q)
            np.testing.assert_allclose(result[0, :, 1:3], np.stack([vy, vm], axis=1), rtol=2e-6)
            weight = result[:, :, 0]
            np.testing.assert_allclose(weight[:2], expected, rtol=0.002)
            # Full-res level 1 applies BLUE precision scaling (count_b / count_a); probe stays unscaled.
            np.testing.assert_allclose(weight[2], expected_ungated, rtol=1e-6)
            assert np.all(weight[:2, 0] < weight[:2, 1]), (variant, weight)
            weights[variant] = {name: dict(zip(cases, map(float, row)))
                                for name, row in zip(('luminance', 'direction', 'ungated'), weight)}
            buffer.release()
            shader.release()
    return weights


def moment_lanes(words):
    return np.ascontiguousarray(words).view('<f2').astype('f4')


def probe_response(current, history, matching, strength):
    def variance(state):
        q2 = state[..., 7] ** 2
        y2 = state[..., 3] ** 2
        population = (1.0-q2)*np.maximum(state[..., 6] ** 2-y2, 0.0) + q2*1.8594836**2*y2
        directional = population + np.maximum(y2 - np.sum(state[..., :3] ** 2, axis=-1), 0.0)
        return q2[..., None] * np.stack((population, directional), axis=-1)

    difference = current.astype('f8') - history
    variance_sum = variance(current.astype('f8')) + variance(history.astype('f8'))
    delta2 = np.stack((difference[..., 3] ** 2, np.sum(difference[..., :3] ** 2, axis=-1)), axis=-1)
    statistic = np.divide(delta2, variance_sum,
        out=np.where(delta2 > 0.0, np.inf, 0.0), where=variance_sum > 0.0)
    lighting = -np.expm1(-strength * (statistic @ [0.75, 0.25]))
    return np.where(matching[..., 0] > 0.0, lighting + (1.0-lighting)*(1.0-matching[..., 1]), 0.0)


def run_variant(ctx, fixture, fast, specular_probe_mode=None):
    settings = (ROOT / "shaders/denoiser/settings.glsl").read_text(encoding="utf-8")
    defaults = dict(re.findall(r"^#define (MOMENT_\w+)[ \t]+([0-9.]+) ", settings, re.M))
    if specular_probe_mode is None:
        specular_probe_mode = int(defaults["MOMENT_SPECULAR_PROBE_MODE"])
    specular_strength = float(defaults["MOMENT_SPECULAR_LAMBDA"])
    roughness_rejection = float(defaults["MOMENT_ROUGHNESS_GATE"])
    # Both non-tile-aligned and non-4-aligned. Test the real Iris image sizes.
    width, height = 67, 23
    size = width, height
    small = width // 2, height // 2
    index = tiled_indices(width, height).reshape(height, width)
    stride = ((width + 7) // 8) * ((height + 7) // 8) * 64
    state = frame_state(width, height)
    frame = ctx.buffer(state)
    frame.bind_to_storage_buffer(1)
    buffers = {binding: ctx.buffer(reserve=stride * 16 * planes)
               for binding, planes in ((0, 6), (2, 8), (3, 5), (4, 4), (6, 2))}
    for binding, buffer in buffers.items():
        buffer.clear()
        buffer.bind_to_storage_buffer(binding)

    # One texture object supplies both the image and sampler descriptors.
    textures = {f'colortex{i}': ctx.texture(size, 4, dtype='u4') for i in range(3, 7)}
    guide_types = {'momentDiffuseDepth': (size, 1, 'f4', 'r32f'),
                   'momentProbeGuide': (small, 4, 'u4', 'rgba32ui'),
                   'momentResponse': (small, 1, 'u4', 'r32ui')}
    for name, (shape, components, dtype, _) in guide_types.items():
        texture = ctx.texture(shape, components, dtype=dtype)
        texture.write(bytes(shape[0] * shape[1] * components * 4))
        textures[name] = texture
    image_units = {name: unit for unit, name in enumerate(guide_types)}
    table = ROOT / 'shaders/denoiser/textures/moment_filter_table.rgba8ui'
    assert not json.loads(table.with_suffix('.rgba8ui.mcmeta').read_text())['texture']['blur']
    textures['momentFilterTable'] = ctx.texture((256, 281), 4, table.read_bytes(), dtype='u1')
    texture_units = {name: unit for unit, name in enumerate(textures)}
    for name, unit in texture_units.items():
        textures[name].filter = (moderngl.NEAREST, moderngl.NEAREST)
        textures[name].use(unit)

    def compile_compute(entry):
        source = gl_source(ROOT/'shaders', entry, {
            'MOMENT_HISTORY_CAP': 4,
            'MOMENT_SPECULAR_PROBE_MODE': specular_probe_mode,
            'DEBUG_VIEW': 43,
        })
        if not fast:
            source = re.sub(r'^#define MOMENT_FAST_RESPONSE\b.*', '', source, flags=re.M)
        for name, (_, _, _, fmt) in guide_types.items():
            unit = image_units[name]
            pattern = rf'layout\({fmt}\) uniform writeonly (\w+ {name};)'
            source = re.sub(pattern, rf'layout(binding={unit}, {fmt}) uniform writeonly \1', source)
        shader = ctx.compute_shader(source)
        bindings = []
        for name, unit in texture_units.items():
            sampler = name + 'Sampler' if name in guide_types else name
            if sampler in shader:
                shader[sampler].value = unit
        for i in range(3, 7):
            if f'colorimg{i}' in shader:
                bindings.append((f'colortex{i}', i))
        for name, unit in image_units.items():
            if name in shader:
                bindings.append((name, unit))
        gx, gy, _ = compute_group_size(shader)
        # Iris parses workGroupsRender and uses dimensional ceil rounding.
        relative = 'const vec2 workGroupsRender = vec2(0.25, 0.25);' in source
        if relative and '#define MOMENT_PROBE 0\n' not in source:
            gx *= 4
            gy *= 4
        return shader, bindings, ((width + gx - 1)//gx, (height + gy - 1)//gy)

    def dispatch(pass_):
        shader, bindings, groups = pass_
        for name, unit in bindings:
            textures[name].bind_to_image(unit, read=False, write=True)
        shader.run(*groups)
        ctx.memory_barrier()

    properties = (ROOT / 'shaders/shaders.properties').read_text(encoding='utf-8')
    optional = {int(n) for n in re.findall(
        r'^program\.composite(\d+)\.enabled = MOMENT_FAST_RESPONSE$', properties, re.M)}
    assert optional == set(range(51, 58)) | set(range(67, 73))
    seed = compile_compute(fixture)
    passes = {n: compile_compute(f'composite{n}.csh') for n in range(50, 82)
              if n != 73 and (fast or n not in optional)}
    for n, (shader, _, groups) in passes.items():
        gx, gy, _ = compute_group_size(shader)
        scale = 4 if n in optional else 1
        assert groups == ((width + gx*scale - 1)//(gx*scale),
                          (height + gy*scale - 1)//(gy*scale)), n

    def plane(words, layer):
        return words.reshape(-1, 4)[index + stride * layer]

    def read_image(name, shape, components):
        return np.frombuffer(textures[name].read(), dtype='<u4').reshape(shape[1], shape[0], components)

    probe_width, probe_height = (width + 3) // 4, (height + 3) // 4
    probe_rows = slice(0, probe_height)
    probe_columns = slice(0, probe_width)
    atlas = 'colortex4'

    def filter_reference():
        # Filter the current seed with the diffuse passes. Paired mode also filters history.
        seeds = read_image(atlas, size, 4)[probe_rows, :2*probe_width].copy()
        results = []
        for start in (0, probe_width):
            words = np.ascontiguousarray(seeds[:, start:start+probe_width])
            if start and specular_probe_mode != 0:
                results.append(moment_lanes(words))
                continue
            textures[atlas].write(words.tobytes(), viewport=(0, 0, probe_width, probe_height))
            for n in range(52, 57):
                dispatch(passes[n])
            result = read_image('colortex5', size, 4)[probe_rows, probe_columns]
            results.append(moment_lanes(result))
        textures[atlas].write(seeds.tobytes(), viewport=(0, 0, 2*probe_width, probe_height))
        return results

    trace = []
    paired_checks = {}
    center = height // 2, width // 2
    probe_center = center[0] // 4, center[1] // 4
    center_tile = tuple(slice(4 * p, 4 * p + 4) for p in probe_center)
    light_step = 0.125
    light_step_alpha = None
    for f in range(1, 13):
        energy = 2.0 if f < 5 else (2.0 + light_step if f == 5 else 8.0)
        frame.write(struct.pack('<i', f), offset=348)
        seed[0]['energy'].value = energy
        seed[0]['surfaceMotionValid'].value = float(f not in (6, 7, 9, 11))
        seed[0]['mirrorImpulse'].value = int(f in (7, 8))
        dispatch(seed)
        for n, pass_ in passes.items():
            if n == 72 and specular_probe_mode != 0:
                preserved = read_image(atlas, size, 4)[probe_rows, probe_width:2*probe_width]
                np.testing.assert_array_equal(preserved, seed_packets[:, probe_width:])
            dispatch(pass_)
            if n == 50 and f == 1:
                diffuse_z = np.frombuffer(textures['momentDiffuseDepth'].read(), dtype='f4').reshape(height, width)
                reflect_z = np.frombuffer(textures['colortex3'].read(), dtype='u4').reshape(height, width, 4)[:, :, 0].view('f4')
                np.testing.assert_allclose([diffuse_z[10, 10], reflect_z[10, 10]], [3.0, 2.0], atol=1e-6)
                assert diffuse_z[4, 4] == 0.0 and reflect_z[4, 4] > 0.0
            if f == 1 and n == 51:
                cells = moment_lanes(read_image(atlas, size, 4))
                assert not np.any(cells[0, 0])
                np.testing.assert_allclose(cells[0, 1, 7], 0.25, atol=0.001)
                np.testing.assert_allclose(cells[5, 16, 7], 1/np.sqrt(9), atol=0.001)
                # Twelve taps of weight 1 and four of weight 0.5.
                np.testing.assert_allclose(cells[0, 3, [3, 6, 7]],
                    [32/14, np.sqrt(80/14), np.sqrt(13)/14], atol=0.002)
                np.testing.assert_allclose(cells[0, 5, [3, 6, 7]], [2, 2, 1], atol=0.001)
            if n == 67:
                seed_packets = read_image(atlas, size, 4)[probe_rows, :2*probe_width]
                matching = moment_lanes(read_image('momentProbeGuide', small, 4)
                    [probe_rows, probe_columns, 1:2])
                if f in (1, 6, 7, 9, 11):
                    assert not np.any(seed_packets[:, probe_width:])
                    assert not np.any(matching[..., 0])
                    assert np.any(seed_packets[:, :probe_width]) == (specular_probe_mode != 0)
                if f == 8:
                    # The same RawRT impulse was spread by the main spatial filter.
                    py, px = probe_center
                    current, history = moment_lanes(seed_packets[py, [px, px + probe_width]])
                    if specular_probe_mode == 0:
                        np.testing.assert_array_equal(history[:7], current[:7])
                        assert history[7] == 1.0
                    else:
                        filtered = moment_lanes(read_image('colortex5', size, 4)[center_tile])
                        np.testing.assert_allclose(history[3], filtered[..., 3].mean(), atol=0.001)
                        assert history[3] < current[3]
                    paired_checks['mirror_impulse_probe_y'] = float(history[3])
                if f == 10:
                    # One sky pixel and one bright pixel without reprojection.
                    current = moment_lanes(seed_packets[1, 1])
                    history = moment_lanes(seed_packets[1, 1 + probe_width])
                    expected = [16.0, 16.0, 1/np.sqrt(14)] if specular_probe_mode == 0 else [
                        (14*16.0 + 128.0)/15, np.sqrt((14*16.0**2 + 128.0**2)/15), 1/np.sqrt(15)]
                    np.testing.assert_allclose(current[[3, 6, 7]], expected, rtol=0.001, atol=0.001)
                    np.testing.assert_allclose(history[[3, 6]], [16.0, 16.0], atol=0.001)
                    np.testing.assert_allclose(matching[1, 1], [14/15, 1.0], atol=0.001)
                    np.testing.assert_allclose(moment_lanes(read_image('colortex6', size, 4)[7, 7])[3], 128.0)
                    paired_checks['partial_history_coverage'] = float(matching[1, 1, 0])
                if f in (5, 10):
                    reference_current, reference_history = filter_reference()
            if n == 72:
                response = moment_lanes(read_image('momentResponse', small, 1)[probe_rows, probe_columns])
                np.testing.assert_array_equal(response[..., 1], matching[..., 0])
                if f in (1, 6, 7, 9, 11):
                    assert not np.any(response)
                if f in (5, 10):
                    expected_response = probe_response(
                        reference_current, reference_history, matching, specular_strength)
                    np.testing.assert_allclose(response[..., 0], expected_response, rtol=0.003, atol=1e-6)
                    if f == 10:
                        assert np.any((response[..., 0] > 0.001) & (response[..., 0] < 0.99))
                        paired_checks['gate_max_abs_error'] = float(
                            np.max(abs(response[..., 0] - expected_response)))
                if f == 12:
                    usable = response[..., 1] > 0.0
                    assert np.any(usable)
                    expected_roughness_response = -np.expm1(-roughness_rejection * 0.25)
                    np.testing.assert_allclose(
                        response[..., 0][usable], expected_roughness_response, atol=0.0006)
                    paired_checks['roughness_only_response'] = float(response[..., 0][usable][0])

        diffuse = np.frombuffer(buffers[2].read(), dtype='u4')
        reflect = np.frombuffer(buffers[3].read(), dtype='u4')
        raw = [moment_lanes(plane(diffuse, 1)), moment_lanes(plane(reflect, 2))]
        filtered = [moment_lanes(plane(diffuse, 6 + f % 2)), moment_lanes(plane(reflect, 3))]
        for channel, (r, t) in enumerate(zip(raw, filtered)):
            assert np.all(np.isfinite(r)) and np.all(np.isfinite(t))
            assert not np.any(t[0:4, 0:4]) and not np.any(r[0:4, 0:4])
            assert not np.any(t[4, 5]) and not np.any(r[4, 5])
            assert (t[4, 4, 7] > 0.0) == (channel == 1)
            assert np.all(t[:, :, 6] >= t[:, :, 3])
            assert np.all(t[:, :, 7] <= 1.0)
            y = energy * (2 if channel else 1)
            if f < 5 or f == 6:
                np.testing.assert_allclose(r[center][[3, 6, 7]],
                    [y, y, 1/np.sqrt(f if f < 5 else 1)], atol=0.001)
                if channel == 0 and f < 5:
                    # The first-frame weighted-reduction stripe can reach the center
                    # over multiple passes. Every packed moment stays in the donor range.
                    inputs = r[r[..., 7] > 0., :7]
                    value = t[center][:7]
                    np.testing.assert_allclose(value, np.clip(value, inputs.min(0), inputs.max(0)), atol=0.003)
                else:
                    np.testing.assert_allclose(t[center][:7], r[center][:7], atol=0.003)
            if f == 5:
                y_old = 2.0 * (channel + 1)
                alpha = (r[center][3] - y_old) / (light_step * (channel + 1))
                expected_b = (1.0 - alpha) * y_old ** 2 + alpha * y ** 2
                np.testing.assert_allclose(r[center][6] ** 2, expected_b, rtol=0.002)
            assert 0.0 < t[center][7] <= r[center][7]
        if f == 5 and fast:
            debug = np.frombuffer(buffers[6].read(), dtype='u4')
            light_step_alpha = plane(debug, 1)[..., 3].view('f4')
        if f in (7, 8):
            # A planar mirror has distinct axes at adjacent pixels. The
            # projected kernel footprint gives these pixels finite support.
            assert raw[1][center][3] == 128.0
            assert 0.0 < filtered[1][center][7] < raw[1][center][7]
            assert 0.0 < filtered[1][center][3] < 128.0
            assert np.count_nonzero(filtered[1][:, :, 3]) > 1
            np.testing.assert_allclose(raw[1][center][7], 1/np.sqrt(f - 6), atol=0.001)

        np.testing.assert_array_equal(plane(reflect, 0)[..., :3], plane(reflect, 3)[..., :3])
        trace.append({'raw_y': [float(x[center][3]) for x in raw],
                      'raw_q': [float(x[center][7]) for x in raw],
                      'filtered_q': [float(x[center][7]) for x in filtered]})

    if not fast:
        # At N=4 the larger root of the capped quadratic gives alpha=2/5.
        expected_y = (2.0 + (2.0 / 5.0) * light_step) * np.array([1.0, 2.0])
        np.testing.assert_allclose(trace[4]['raw_y'], expected_y, atol=0.002)
        np.testing.assert_allclose(trace[4]['raw_q'], [0.5, 0.5], atol=0.002)

    # Place the optical axis at the RT pixel center and move along it. The
    # central donor keeps full coverage, isolating the projected area effect.
    projection = np.frombuffer(state[64:128], dtype='f4').reshape(4, 4).T.copy()
    projection[0, 2] = 1.0 - 2.0 * (center[1] + 0.5) / width
    projection[1, 2] = 1.0 - 2.0 * (center[0] + 0.5) / height
    write_frame_camera(state, projection)
    seed[0]['energy'].value = 2.0
    seed[0]['surfaceMotionValid'].value = 1.0
    seed[0]['mirrorImpulse'].value = 0
    zoom = {}
    for name, mode, advance in (
        ('approach_blended_reflection', 1, 0.75),
        ('approach_mirror', 2, 0.75),
        ('approach_environment', 3, 0.75),
        ('retreat_mirror', 2, -0.75),
    ):
        for buffer in buffers.values():
            buffer.clear()
        struct.pack_into('<i', state, 348, 20)
        struct.pack_into('<3f', state, 272, 0.0, 0.0, 0.0)
        frame.write(state)
        seed[0]['zoomReflection'].value = mode
        seed[0]['cameraAdvance'].value = 0.0
        dispatch(seed)
        for pass_ in passes.values():
            dispatch(pass_)

        frame.write(struct.pack('<i', 21), offset=348)
        frame.write(struct.pack('<3f', 0.0, 0.0, -advance), offset=272)
        seed[0]['cameraAdvance'].value = advance
        dispatch(seed)
        diffuse = np.frombuffer(buffers[2].read(), dtype='u4')
        diffuse_meta = plane(diffuse, 5)[center][2:].view('f4')
        optical_diffuse_q = moment_lanes(plane(diffuse, 3)[center])[7]
        for n, pass_ in passes.items():
            if n < 66:
                dispatch(pass_)
        dispatch(passes[66])
        reflect = np.frombuffer(buffers[3].read(), dtype='u4')
        specular_words = plane(reflect, 4)
        specular_meta = specular_words[center].view('f4')
        inv_hit, filtered_increase = moment_lanes(specular_words[center][1:2])
        expected_inv_hit = 0.0 if mode == 3 else float(np.float16(1.0 / (0.5 + 0.25)))
        np.testing.assert_allclose(inv_hit, expected_inv_hit, atol=0.005 if mode == 1 else 1e-6)
        np.testing.assert_allclose([diffuse_meta[1], specular_meta[0]], [1.0, 1.0], atol=1e-5)
        optical_q = [optical_diffuse_q, moment_lanes(plane(reflect, 0)[center])[7]]
        np.testing.assert_array_equal(optical_q, [1.0, 1.0])
        scale = 0.298475 * np.log(39.4115 - 39.0029 * 0.75) if mode == 1 else 1.0
        virtual_depth = 2.0 + 0.5 * scale
        qs = max(2.0 / (2.0 - advance), 1.0)
        qv = max(virtual_depth / (virtual_depth - advance), 1.0) if mode != 3 else 1.0
        expected = [max(3.0 / (3.0 - advance), 1.0), (1.0 - scale) * qs + scale * qv]
        corrected = 1.0 + np.array([diffuse_meta[0], specular_meta[3]])
        np.testing.assert_allclose(corrected, expected, atol=0.0015, err_msg=name)

        case = {'history_q': corrected.tolist()}
        if fast:
            # Each supported tap is on the same depth plane in this fixture.
            tile_meta = specular_words[center_tile]
            weights = tile_meta[..., 0].view('f4')
            if specular_probe_mode == 0:
                base_q = moment_lanes(plane(reflect, 0)[center_tile])[..., 7]
                increase = tile_meta[..., 3].view('f4')
            else:
                previous_q = moment_lanes(plane(reflect, 3)[center])[7]
                np.testing.assert_allclose(filtered_increase, previous_q * (expected[1] - 1.0),
                                           atol=0.0015, err_msg=name)
                base_q = moment_lanes(read_image('colortex5', size, 4)[center_tile])[..., 7]
                increase = moment_lanes(tile_meta[..., 1:2])[..., 1]
            expected_probe_q = min(float(np.average(base_q + increase, weights=weights)), 1.0)

        # The signals agree during camera motion, leaving the standard temporal weight.
        for n, pass_ in passes.items():
            if n > 66:
                dispatch(pass_)
            if n == 67:
                y, x = probe_center
                reduced_history = moment_lanes(read_image(atlas, size, 4)[y, x + probe_width])
                np.testing.assert_allclose(reduced_history[7], expected_probe_q, atol=0.0015,
                                           err_msg=name)
                case['probe_history_q'] = float(reduced_history[7])

        diffuse = np.frombuffer(buffers[2].read(), dtype='u4')
        reflect = np.frombuffer(buffers[3].read(), dtype='u4')
        raw_q = [float(moment_lanes(plane(diffuse, 1)[center])[7]),
                 float(moment_lanes(plane(reflect, 2)[center])[7])]
        q_next = 1.0 / np.sqrt(1.0 + np.reciprocal(np.square(corrected)))
        np.testing.assert_allclose(raw_q, q_next, atol=0.0015, err_msg=name)
        case['temporal_q'] = raw_q
        zoom[name] = case

    return {'dispatches': len(passes), 'frames': trace, 'projection_area': zoom, **paired_checks}, light_step_alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true',
                        help='Run in the standalone context (also the default).')
    parser.parse_args()
    if os.name == 'nt':
        ctypes.windll.kernel32.SetErrorMode(0x8003)
    report_dir = ROOT / 'temp/moment_split_audit'
    report_dir.mkdir(parents=True, exist_ok=True)
    fixture = report_dir / 'trace_fixture.csh'
    fixture.write_text(FIXTURE, encoding='utf-8')
    ctx = moderngl.create_standalone_context(require=430)
    spatial_confidence = check_spatial_confidence(ctx, report_dir)
    off, _ = run_variant(ctx, fixture, False)
    current, current_alpha = run_variant(ctx, fixture, True, specular_probe_mode=1)
    paired, paired_alpha = run_variant(ctx, fixture, True, specular_probe_mode=0)
    alpha_difference = abs(current_alpha - paired_alpha)
    y, x = np.unravel_index(np.argmax(alpha_difference), alpha_difference.shape)
    assert alpha_difference[y, x] > 0.001
    report = {'renderer': ctx.info['GL_RENDERER'], 'resolution': [67, 23],
              'spatial_confidence': spatial_confidence,
              'response_off': off,
              'response_on': current, 'paired_response': paired,
              'light_step_comparison': {'pixel_xy': [int(x), int(y)],
                                        'current_only_alpha': float(current_alpha[y, x]),
                                        'paired_alpha': float(paired_alpha[y, x])}}
    for baseline_y, legacy_y in zip(report['response_off']['frames'][4]['raw_y'],
                                    report['response_on']['frames'][4]['raw_y']):
        assert legacy_y > baseline_y + 0.02, (baseline_y, legacy_y)
    serialized = json.dumps(report, indent=2)
    (report_dir / 'report.json').write_text(serialized+'\n', encoding='utf-8')
    print(serialized)


if __name__ == '__main__':
    main()
