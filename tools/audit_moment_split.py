"""Run the production split denoiser on a hidden, untimed OpenGL fixture."""

import argparse
import ctypes
import json
import os
import re
import struct

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, compute_group_size, frame_state, gl_source, tiled_indices


FIXTURE = '''#version 430 core
layout(local_size_x = 8, local_size_y = 8) in;
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/history/diffuse_reprojection.glsl"
uniform float energy;
uniform float surfaceMotionValid;
uniform int mirrorImpulse;

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(p, resolution_global))) return;
    vec3 ray = reconstructPrimaryRay(p);
    vec3 normal = vec3(0, 0, 1);
    float r = mirrorImpulse != 0 ? 0.0 : 0.25;
    bool sky = all(lessThan(p, uvec2(4))) || all(equal(p, uvec2(5, 4)));
    bool diffuseSky = sky || all(equal(p, uvec2(4)));
    float specularDistance = 2.0 / -ray.z;
    float diffuseDistance = 3.0 / -ray.z;
    writePrimaryGeometry(p, normal, r * r, 0, normal, sky ? -1.0 : specularDistance);
    writeSurfaceMotion(p, vec3(0.0), surfaceMotionValid);
    if (diffuseSky) {
        writeDiffuseSurfaceInvalid(p);
        writeDiffuseLightRTSky(p);
        invalidatePreparedDiffuseHistory(p, uint(frame_id));
    } else {
        writeDiffuseSurface(p, normal, normal, diffuseDistance, vec3(1.0), r,
            vec3(0.0), surfaceMotionValid);
        writeDiffuseLightRT(p, MaxEntEncoding(vec4(0, 0, 0.5, 1) * energy,
            vec2(0.125, -0.0625) * energy), energy);
        prepareDiffuseDenoisedSurfaceReprojection(p, ray * diffuseDistance,
            normal, vec3(0.0), surfaceMotionValid, uint(frame_id),
            rtPrevViewProjection, mat3(rtModelView), rtProjectionParams);
    }
    float reflectEnergy = sky ? 0.0 : 2.0 * energy;
    if (mirrorImpulse != 0)
        reflectEnergy = all(equal(p, resolution_global / 2u)) ? 128.0 : 0.0;
    writeReflMaxEnt(p, SpecularMaxEnt(vec4(0, 0, 0.5, 1) * reflectEnergy,
        vec2(0.125, -0.0625) * reflectEnergy), 0.5, 0.0);
}
'''


def moment_lanes(words):
    return np.ascontiguousarray(words).view('<f2').astype('f4')


def run_variant(ctx, fixture, fast):
    # Both non-tile-aligned and non-4-aligned. Test the real Iris image sizes.
    width, height = 67, 23
    size = width, height
    small = width // 2, height // 2
    index = tiled_indices(width, height).reshape(height, width)
    stride = ((width + 7) // 8) * ((height + 7) // 8) * 64
    state = frame_state(width, height)
    projection = np.array([[1.2, 0, 0.001, 0], [0, 1.7, -0.002, 0],
                           [0, 0, -1.0001, -0.2], [0, 0, -1, 0]], dtype='f4')
    for offset in (64, 128):
        state[offset:offset+64] = projection.T.tobytes()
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
                   'momentResponse': (small, 1, 'u4', 'r32ui'),
                   'momentLobeA': (small, 1, 'u4', 'r32ui'),
                   'momentLobeB': (small, 1, 'u4', 'r32ui')}
    for name, (shape, components, dtype, _) in guide_types.items():
        texture = ctx.texture(shape, components, dtype=dtype)
        texture.write(bytes(shape[0] * shape[1] * components * 4))
        textures[name] = texture
    image_units = dict(zip(guide_types, (0, 1, 2, 6, 7)))
    table = ROOT / 'shaders/denoiser/textures/moment_filter_256x281.rgba8ui'
    assert not json.loads(table.with_suffix('.rgba8ui.mcmeta').read_text())['texture']['blur']
    textures['momentFilterTable'] = ctx.texture((256, 281), 4, table.read_bytes(), dtype='u1')
    texture_units = {name: unit for unit, name in enumerate(textures)}
    for name, unit in texture_units.items():
        textures[name].filter = (moderngl.NEAREST, moderngl.NEAREST)
        textures[name].use(unit)

    def compile_compute(entry):
        source = gl_source(ROOT/'shaders', entry, {'MOMENT_HISTORY_CAP': 4})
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
    assert optional == set(range(51, 58)) | set(range(66, 72)) | {73}
    seed = compile_compute(fixture)
    passes = {n: compile_compute(f'composite{n}.csh') for n in range(50, 82)
              if fast or n not in optional}
    expected_probe = ({51, 52, 53, 54, 55, 56, 57, 66, 67, 68, 69, 70, 71, 73}
                      if fast else set())
    for n, (shader, _, groups) in passes.items():
        gx, gy, _ = compute_group_size(shader)
        scale = 4 if n in expected_probe else 1
        assert groups == ((width + gx*scale - 1)//(gx*scale),
                          (height + gy*scale - 1)//(gy*scale)), n

    def plane(words, layer):
        return words.reshape(-1, 4)[index + stride * layer]

    trace = []
    center = height // 2, width // 2
    for f in range(1, 9):
        energy = 2.0 if f < 5 else (32.0 if f == 5 else 8.0)
        frame.write(struct.pack('<i', f), offset=348)
        seed[0]['energy'].value = energy
        seed[0]['surfaceMotionValid'].value = float(f not in (6, 7))
        seed[0]['mirrorImpulse'].value = int(f >= 7)
        dispatch(seed)
        for n, pass_ in passes.items():
            dispatch(pass_)
            if n == 50 and f == 1:
                diffuse_z = np.frombuffer(textures['momentDiffuseDepth'].read(), dtype='f4').reshape(height, width)
                reflect_z = np.frombuffer(textures['colortex3'].read(), dtype='u4').reshape(height, width, 4)[:, :, 0].view('f4')
                np.testing.assert_allclose([diffuse_z[10, 10], reflect_z[10, 10]], [3.0, 2.0], atol=1e-6)
                assert diffuse_z[4, 4] == 0.0 and reflect_z[4, 4] > 0.0
            if f == 1 and n in (51, 66):
                cells = moment_lanes(np.frombuffer(textures['colortex4'].read(), dtype='u4').reshape(height, width, 4))
                assert not np.any(cells[0, 0])
                np.testing.assert_allclose(cells[0, 1, 7], 0.25, atol=0.001)
                np.testing.assert_allclose(cells[5, 16, 7], 1/np.sqrt(9), atol=0.001)
                if n == 66:
                    guide = np.frombuffer(textures['momentProbeGuide'].read(), dtype='u4')
                    roughness_word = int(guide.reshape(small[1], small[0], 4)[2, 8, 2]) & 0x7fff
                    effective_r = np.uint16(roughness_word).view('f2') / 1024.0
                    assert 0.25 < effective_r <= 1.0, effective_r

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
                np.testing.assert_allclose(t[center][:7], r[center][:7], atol=0.003)
            if f == 5:
                alpha = (r[center][3] - 2.0 * (channel + 1)) / (30.0 * (channel + 1))
                expected_b = (1.0 - alpha) * (2.0 * (channel + 1)) ** 2 + alpha * y ** 2
                np.testing.assert_allclose(r[center][6] ** 2, expected_b, rtol=0.002)
            assert 0.0 < t[center][7] <= r[center][7]
        if f >= 7:
            # At roughness zero the neighboring view rays have distinct axes.
            # Further spatial stages must preserve the isolated reflected ray.
            np.testing.assert_allclose(filtered[1][center], raw[1][center], atol=0.001)
            assert filtered[1][center][3] == 128.0
            assert np.count_nonzero(filtered[1][:, :, 3]) == 1
            np.testing.assert_allclose(raw[1][center][7], 1/np.sqrt(f - 6), atol=0.001)

        np.testing.assert_array_equal(plane(diffuse, 3), plane(diffuse, 6 + f % 2))
        np.testing.assert_array_equal(plane(reflect, 0)[..., :3], plane(reflect, 3)[..., :3])
        trace.append({'raw_y': [float(x[center][3]) for x in raw],
                      'raw_q': [float(x[center][7]) for x in raw],
                      'filtered_q': [float(x[center][7]) for x in filtered]})

    if not fast:
        # At N=4 the larger root of the capped quadratic gives alpha=2/5.
        np.testing.assert_allclose(trace[4]['raw_y'], [14.0, 28.0], atol=0.02)
        np.testing.assert_allclose(trace[4]['raw_q'], [0.5, 0.5], atol=0.002)
    return {'dispatches': len(passes), 'frames': trace}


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
    report = {'renderer': ctx.info['GL_RENDERER'], 'resolution': [67, 23],
              'response_off': run_variant(ctx, fixture, False),
              'response_on': run_variant(ctx, fixture, True)}
    for off, on in zip(report['response_off']['frames'][4]['raw_y'],
                       report['response_on']['frames'][4]['raw_y']):
        assert on > off + 0.02, (off, on)
    serialized = json.dumps(report, indent=2)
    (report_dir / 'report.json').write_text(serialized+'\n', encoding='utf-8')
    print(serialized)


if __name__ == '__main__':
    main()
