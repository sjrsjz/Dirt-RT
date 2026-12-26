"""Run an untimed L1 reprojection and lighting audit without a window."""

from __future__ import annotations

import argparse
import json
import math

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, frame_state, gl_source, write_frame_camera


FIXTURE = r'''#version 430 core
layout(local_size_x=8, local_size_y=8) in;
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/history/screen_diffuse_cache.glsl"
#include "/lib/lighting/diffuse_maxent.glsl"

layout(std430, binding=8) readonly buffer Queries { vec4 query[]; };
layout(std430, binding=9) writeonly buffer Results { vec4 result[]; };
uniform uint queryCount;
uniform uint queryEyeMedium;
uniform bool prepareHistory;

void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    mat3 viewToWorld = transpose(mat3(rtModelView));
    vec3 normal = viewToWorld * vec3(0, 0, 1);
    if (prepareHistory) {
        if (any(greaterThanEqual(p, resolution_global))) return;
        vec3 ray = reconstructPrimaryRay(p);
        vec3 position = ray * (2.0 / -dot(normal, ray));
        bool wrongNormal = all(equal(p, uvec2(12, 11)))
            || (p.x == 13u && (p.y == 7u || p.y == 8u));
        writeDiffuseHistGeo(p, position, wrongNormal ? -normal : normal, 16.0);
        float y = all(equal(p, uvec2(6, 9))) ? 0.0
            : 3.0 + 0.125 * float(p.x) + 0.25 * float(p.y);
        float q = all(equal(p, uvec2(14, 9))) ? 0.0 : 0.25;
        writeDiffuseDenoisedCurrentRaw(p, momentPack(
            MomentState(vec4(y * normal, y), vec2(0.0), y, q)));
        return;
    }

    if (p.y != 0u || p.x >= queryCount) return;
    vec4 test = query[p.x];
    vec2 ndc = (test.xy + 0.5) / vec2(resolution_global) * 2.0 - 1.0;
    vec3 ray = reconstructPrimaryRayNdc(ndc);
    vec3 position = ray * (test.z / -dot(normal, ray));
    MaxEntEncoding incident;
    bool found = readScreenDiffuseCache(position, normal, uint(test.w), queryEyeMedium, incident);
    vec3 lighting = found ? projectDiffuseLighting(incident, normal, normal,
        -normal, 0.0, vec3(.3, .6, .9), true) : vec3(0.0);
    result[p.x] = vec4(lighting, found ? 1.0 : 0.0);
}
'''


def run(ctx, folder):
    width, height = 32, 24
    state = frame_state(width, height)
    theta = math.radians(27.0)
    c, s = math.cos(theta), math.sin(theta)
    view = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0],
                     [0, 0, 0, 1]], dtype='f4')
    sx, sy, jx, jy = 1.2, 1.7, .013, -.015
    projection = np.array([[sx, 0, jx, 0], [0, sy, jy, 0],
                           [0, 0, -1.01, -.2], [0, 0, -1, 0]], dtype='f4')
    write_frame_camera(state, projection, view)
    frame = ctx.buffer(state)
    frame.bind_to_storage_buffer(1)
    history = ctx.buffer(reserve=width * height * 16 * 8)
    history.clear()
    history.bind_to_storage_buffer(2)

    tests = [
        ('integer pixel', (5, 5, 2, 4), True, 4.875),
        ('fractional pixel', (8.25, 10.5, 2, 4), True, 6.65625),
        ('valid black', (6, 9, 2, 4), True, 0.0),
        ('opposite normal', (12, 11, 2, 4), False, 0.0),
        ('insufficient coverage', (12.75, 7.5, 2, 4), False, 0.0),
        ('empty moment packet', (14, 9, 2, 4), False, 0.0),
        ('stale frame stamp', (5, 5, 2, 6), False, 0.0),
        ('occluder depth', (5, 5, 3, 4), False, 0.0),
        ('screen edge', (31.75, 8, 2, 4), False, 0.0),
        ('outside the frame', (-0.75, 8, 2, 4), False, 0.0),
        ('behind the camera', (5, 5, -2, 4), False, 0.0),
    ]
    queries = ctx.buffer(np.array([test[1] for test in tests], dtype='f4').tobytes())
    results = ctx.buffer(reserve=len(tests) * 16)
    queries.bind_to_storage_buffer(8)
    results.bind_to_storage_buffer(9)
    source = folder / 'fixture.csh'
    source.write_text(FIXTURE, encoding='utf-8')
    shader = ctx.compute_shader(gl_source(ROOT / 'shaders', source))
    shader['queryCount'].value = len(tests)
    shader['prepareHistory'].value = True
    shader.run(width // 8, height // 8)
    ctx.memory_barrier()
    shader['prepareHistory'].value = False
    shader['queryEyeMedium'].value = 0
    shader.run((len(tests) + 7) // 8)
    ctx.memory_barrier()
    actual = np.frombuffer(results.read(), dtype='f4').reshape(-1, 4)
    np.testing.assert_array_equal(actual[:, 3], [test[2] for test in tests])
    expected_lighting = np.array([test[3] for test in tests])[:, None] * np.array([.3, .6, .9]) / math.pi
    np.testing.assert_allclose(actual[:, :3], expected_lighting, atol=5e-5)
    medium_cases = {}
    for name, previous, current, found in (
        ('water to water', 1, 1, True),
        ('air to water', 0, 1, False),
        ('water to air', 1, 0, False),
        ('lava to lava', 2, 2, False),
    ):
        frame.write(np.array([previous], dtype='<u4').tobytes(), offset=352)
        shader['queryEyeMedium'].value = current
        shader.run((len(tests) + 7) // 8)
        ctx.memory_barrier()
        sample = np.frombuffer(results.read(), dtype='f4')[:4]
        assert bool(sample[3]) == found, name
        np.testing.assert_allclose(sample[:3], expected_lighting[0] if found else 0.0, atol=5e-5)
        medium_cases[name] = bool(sample[3])

    return dict(cases={test[0]: bool(row[3]) for test, row in zip(tests, actual)},
                medium_cases=medium_cases,
                max_lighting_error=float(np.max(np.abs(actual[:, :3] - expected_lighting))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true', required=True)
    parser.parse_args()
    folder = ROOT / 'temp/screen_diffuse_cache_audit'
    folder.mkdir(parents=True, exist_ok=True)
    ctx = moderngl.create_standalone_context(require=430)
    try:
        report = run(ctx, folder)
    finally:
        ctx.release()
    text = json.dumps(report, indent=2) + '\n'
    (folder / 'report.json').write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
