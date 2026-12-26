"""Exercise the production RTWSM bounds, DDA, and fog integrators on synthetic sunlight."""

import struct

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, frame_state, gl_source


PROBE = """
layout(local_size_x = 1) in;
layout(std430, binding = 9) readonly buffer Cases { vec4 rays[]; };
layout(std430, binding = 10) writeonly buffer Results { vec4 results[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    vec3 dir = rays[i].xyz;
    float distance = fogViewLength(dir, rays[i].w);
    float depth;
    bool hit;
    vec3 light = integrateFogSun(dir, distance, 0.5, depth, hit);
    vec3 edge = integrateFogSunEdge(dir, distance, 0.5);
    // This column is only visible beyond the original 128-block sphere.
    bool visible = fogShadowColumnInView(vec3(100.0, 0.0, 0.0),
        atmosphereLuts.sunDirection, 0.1);
    results[i] = vec4(distance, hit ? depth : -1.0, light.x, visible ? edge.x : -1.0);
}
"""


def main():
    ctx = moderngl.create_standalone_context(require=430)
    shaders = ROOT / 'shaders'
    opts = {'VOLUMETRIC_FOG_DISTANCE': '128.0', 'VOLUMETRIC_FOG_EXTINCTION': '0.0025'}
    bounds = ctx.compute_shader(gl_source(shaders, 'composite4.csh', opts))
    probe = ctx.compute_shader(gl_source(shaders, 'lib/volume_fog/integrate.glsl', opts) + PROBE)
    frame = frame_state(1920, 1080)
    frame_buf = ctx.buffer(frame)
    frame_buf.bind_to_storage_buffer(1)
    # Looking down -Z at the sun. A constant atmosphere isolates the fog term.
    atmosphere = bytearray(1024 * 1024)
    struct.pack_into('3f', atmosphere, 0, 0, 0, -1)
    atmosphere[48:48+256*64*8] = struct.pack('4e', 1, 1, 1, 0) * (256*64)
    lut = ctx.buffer(atmosphere)
    lut.bind_to_storage_buffer(7)
    atlas = bytearray(96 + 512*512*4)
    struct.pack_into('12f', atlas, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1/513, 384/513)
    span = 2 * np.arcsinh(132/6)
    struct.pack_into('8f', atlas, 48, *([6, -span/2, span, 1/span] * 2))
    struct.pack_into('2I', atlas, 88, 3, 0x53465348)
    # The plane casts a shadow until t=200 along the 30 degree test ray.
    plane = 200 * np.cos(np.pi/6) + .05
    np.frombuffer(atlas, dtype='f4', offset=96)[:] = (384-plane)/513
    shadow = ctx.buffer(atlas)
    shadow.bind_to_storage_buffer(8)
    texture = ctx.texture((128, 160), 2, dtype='f4')
    texture.bind_to_image(0, read=False)
    texture.use(0)
    bounds.run(32, 32)
    ctx.memory_barrier()
    angles = np.deg2rad([30, 30, 30, 30, 0, 90, 150, 180])
    surfaces = np.array([-1, 180, 220, 500, -1, -1, -1, -1])
    rays = np.column_stack([np.sin(angles), np.zeros_like(angles), -np.cos(angles), surfaces])
    inputs = ctx.buffer(rays.astype('f4').tobytes())
    outputs = ctx.buffer(reserve=16*len(rays))
    inputs.bind_to_storage_buffer(9)
    outputs.bind_to_storage_buffer(10)
    probe.run(len(rays))
    ctx.memory_barrier()
    result = np.frombuffer(outputs.read(), dtype='f4').reshape(-1,4)
    print(ctx.info['GL_RENDERER'], 'distance, shaft entry, incident, edge incident')
    print(result)
    distance, entry, light, edge = result.T
    np.testing.assert_allclose(distance, [256,180,220,256,383,128,128,128], atol=.001)
    np.testing.assert_allclose(entry, [200,-1,200,200,plane-.05,-1,-1,-1], atol=.001)
    expected = np.where(entry >= 0, np.exp(-.0025*128) *
        (np.exp(-.0025*entry)-np.exp(-.0025*distance)) / -np.expm1(-.0025*distance), 0)
    for measured in (light, edge):
        np.testing.assert_allclose(measured, expected, atol=2e-6)


if __name__ == '__main__':
    main()
