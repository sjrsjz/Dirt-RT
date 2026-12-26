"""GPU regression cases for the solar fog history and display filter."""

import struct

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, frame_state, gl_source, tiled_indices


def main():
    ctx = moderngl.create_standalone_context(require=430)
    print(ctx.info['GL_RENDERER'])
    # Odd dimensions exercise the half-resolution border and partial groups.
    width, height = 67, 39
    w, h = width // 2, height // 2
    groups = ((w+7)//8, (h+7)//8)
    frame = frame_state(width, height)
    camera = ctx.buffer(frame)
    camera.bind_to_storage_buffer(1)

    def set_frame(number, valid=True):
        struct.pack_into('i', frame, 348, number)
        struct.pack_into('6I', frame, 400, number, 0x53464F47, number-1,
                         0x53464F47 if valid else 0, number, 0x53465348)
        camera.write(frame)

    def program(entry):
        src = gl_source(ROOT / 'shaders', entry)
        # Explicit image units avoid driver-dependent uimage uniform updates.
        for unit, suffix in enumerate(('', 'B')):
            name = 'uniform uimage2D solarFogHalf' + suffix + ';'
            src = src.replace('layout(rgba32ui) ' + name,
                              f'layout(binding={unit}, rgba32ui) ' + name)
        return ctx.compute_shader(src)

    temporal = program('composite5.csh')
    spatial = program('composite6.csh')
    temporal['resolution'].value = width, height
    temporal['solarFogShadowBoundsSampler'].value = 0
    temporal['aaaRtBlueNoise'].value = 1
    bounds = ctx.texture((128,160), 2, np.ones((160,128,2), dtype='f4'), dtype='f4')
    bounds.use(0)
    noise = ctx.texture((256,64), 2, bytes(256*64*2))
    noise.use(1)
    images = [ctx.texture((w,h), 4, dtype='u4') for _ in range(2)]
    for i, image in enumerate(images):
        image.bind_to_image(i)
        image.use(2+i)
    display = ctx.compute_shader(gl_source(ROOT / 'shaders', 'lib/volume_fog/composite.glsl',
        {'VOLUMETRIC_FOG_DISTANCE': '128.0', 'VOLUMETRIC_FOG_EXTINCTION': '0.0025'}) + """
layout(local_size_x=1) in;
layout(std430, binding=10) writeonly buffer DisplayProbe { vec4 probe; };
uniform float surfaceDistance;
uniform vec3 surfaceRadiance;
void main() {
    uvec2 pixel = (resolution_global / 4u) * 2u + 1u;
    vec3 dir = vec3(0.0, 0.0, -1.0);
    if (surfaceDistance == 0.0) probe = vec4(sampleFogSun(pixel, dir, 10.0), 1.0);
    else if (surfaceDistance < 0.0) probe = vec4(compositeFogSky(surfaceRadiance, pixel, dir), 1.0);
    else probe = vec4(compositeFogSurface(surfaceRadiance, pixel, dir, surfaceDistance), 1.0);
}
""")
    display['solarFogShadowBoundsSampler'].value = 0
    display['aaaRtBlueNoise'].value = 1
    display['solarFogHalfSampler'].value = 2
    display['solarFogHalfBSampler'].value = 3
    result = ctx.buffer(reserve=16)
    result.bind_to_storage_buffer(10)
    geom = np.zeros((((width+7)//8)*((height+7)//8)*64, 4), dtype='f4')
    geom[tiled_indices(width,height),3] = 10
    gbuffer = ctx.buffer(geom.tobytes())
    gbuffer.bind_to_storage_buffer(0)
    atm = bytearray(1024*1024)
    struct.pack_into('3f', atm, 0, 1, 0, 0)
    struct.pack_into('I', atm, 32, 0x41544D57)
    atm[48:48+256*64*8] = struct.pack('4e', 1,1,1,0) * (256*64)
    lut = ctx.buffer(atm)
    lut.bind_to_storage_buffer(7)
    shadow = bytearray(96 + 512*512*4)
    struct.pack_into('12f', shadow, 0, 0,1,0,0, 0,0,1,0, -1/513,0,0,384/513)
    span = 2*np.arcsinh(132/6)
    struct.pack_into('8f', shadow, 48, *([6, -span/2, span, 1/span]*2))
    np.frombuffer(shadow, dtype='f4', offset=96)[:] = 1
    atlas = ctx.buffer(shadow)
    atlas.bind_to_storage_buffer(8)

    def read(index):
        return np.frombuffer(images[index].read(), dtype='u4').reshape(h,w,4).copy()

    def rgba(words):
        return words.view('f2')[...,:4].astype('f4')

    def dispatch(shader):
        shader.run(*groups)
        ctx.memory_barrier()

    for n in range(1,17):
        set_frame(n, n > 1)
        dispatch(temporal)
        before = read(n%2)
        np.testing.assert_allclose(rgba(before)[...,3], min(n,12), atol=.02)
        dispatch(spatial)
        np.testing.assert_array_equal(read(n%2), before)
        filtered = rgba(read(1-n%2))
        np.testing.assert_allclose(filtered[...,:3], rgba(before)[...,:3], atol=.001)
        assert np.all(filtered[...,3] == 0)
    print('Static accumulation reaches 12, both parities preserve unfiltered history')

    # Translate the previous camera across the viewing ray. The previous
    # surface stays at a constant radius, so the history becomes less reliable.
    y,x = h//2,w//2
    blends = []
    original = read(0)
    dark = original.copy()
    dark.view('f2')[...,:3] = 0
    images[0].write(dark.tobytes())
    for dx in [0, .25, .5, 1, 2, 20]:
        struct.pack_into('f', frame, 320, dx)
        set_frame(17)
        dispatch(temporal)
        blends.append(1-rgba(read(1))[y,x,0]/rgba(original)[y,x,0])
    print('Lateral translation history weights', np.round(blends,4))
    assert np.all(np.diff(blends)<0) and abs(blends[-1])<.001
    struct.pack_into('f', frame, 320, 0)
    set_frame(17, False)
    dispatch(temporal)
    np.testing.assert_allclose(rgba(read(1))[...,3], 1)

    # Dirac response at grazing sunlight (w=0), depth/gap rejection and
    # independence from the frame count. Compare to a normalized CPU kernel.
    impulse = dark.copy()
    impulse.view('f2')[y,x,:3] = 1
    kernel = np.exp(-.5*(np.arange(-3,4)/1.5)**2)
    kernel /= kernel.sum()
    for i, axis in enumerate([(1,0,0),(0,1,0)]):
        set_frame(18+i)
        lut.write(struct.pack('3f', *axis))
        impulse.view('f2')[...,3] = 1 if i else 12
        images[i].write(impulse.tobytes())
        dispatch(spatial)
        target = np.zeros((h,w))
        if i:
            target[y-3:y+4,x] = kernel
        else:
            target[y,x-3:x+4] = kernel
        np.testing.assert_allclose(rgba(read(1-i))[...,0], target, atol=.0002)
        display.run()
        ctx.memory_barrier()
        np.testing.assert_allclose(struct.unpack_from('f', result.read())[0], kernel[3], atol=.0002)
    for endpoint, gap in [(30,0),(10,8),(10,-1)]:
        discontinuity = impulse.copy()
        discontinuity.view('f4')[y,x,2:] = [endpoint, gap]
        images[1].write(discontinuity.tobytes())
        dispatch(spatial)
        np.testing.assert_allclose(rgba(read(0))[...,0], rgba(impulse)[...,0], atol=.001)
    print('Fixed Gaussian, axis rotation, no cross-depth, cross-gap or missed-shaft leakage')

    # A bright blue cumulative aerial LUT with full camera sky visibility.
    # All view directions have the same radiance and optical depth ramp.
    set_frame(20)
    lut.write(struct.pack('2f', .256, 1.0), offset=20)
    aerial_start = 48 + 8*(256*64 + 32*32 + 128*64*3)
    ramp = np.array([.1,.3,1,0, .05,.1,.2,0])
    for layer in range(24):
        record = (ramp*(layer/23)**2).astype('f2').tobytes()
        lut.write(record*(48*32), offset=aerial_start + layer*48*32*16)

    def composite(distance, rgb, sun=0.0):
        field = dark.copy()
        field.view('f2')[...,:3] = sun
        field.view('f4')[...,2] = 128 if distance < 0 else min(distance, 128)
        images[1].write(field.tobytes())
        display['surfaceDistance'].value = distance
        display['surfaceRadiance'].value = rgb
        display.run()
        ctx.memory_barrier()
        return np.frombuffer(result.read(), dtype='f4')[:3]

    black, white = (0.,0.,0.), (1.,1.,1.)
    for dist in (10, 64, 128, 129, 192):
        transmittance = np.exp(-.0025*min(dist,128))
        tail = ramp[:3] * (max(dist-128,0)/256)
        np.testing.assert_allclose(composite(dist, black), transmittance*tail, atol=.0004)
        clear = np.exp(-ramp[4:7]*dist/256) + tail
        np.testing.assert_allclose(composite(dist, white), transmittance*clear, atol=.0004)
    assert np.all(composite(64, black, 0.5) > 0)
    sky = np.exp(-.32) + ((1-np.exp(-.32))/.32-np.exp(-.32))*ramp[:3]*.5
    np.testing.assert_allclose(composite(-1, white), sky, atol=.0004)
    print('Shadowed local air, lit shafts, extinction, distant aerial tail and sky passed')


if __name__ == '__main__':
    main()
