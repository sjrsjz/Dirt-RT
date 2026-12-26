"""Compare bloom, exposure and auxiliary shader math with a baseline on OpenGL.

Both shader trees execute against the same synthetic input. Timestamp queries
measure individual compute dispatches.
"""
from pathlib import Path
import argparse
import ctypes
import ctypes.util
from functools import lru_cache
from math import ceil
import os
import json
import re
import struct
import time

import moderngl
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def gl_get_program_iv():
    if os.name == 'nt':
        library = ctypes.WinDLL('opengl32')
        library.wglGetProcAddress.argtypes = [ctypes.c_char_p]
        library.wglGetProcAddress.restype = ctypes.c_void_p
        address = library.wglGetProcAddress(b'glGetProgramiv')
        if not address: raise RuntimeError('glGetProgramiv unavailable')
        return ctypes.WINFUNCTYPE(None, ctypes.c_uint, ctypes.c_uint,
                                  ctypes.POINTER(ctypes.c_int))(address)
    library = ctypes.CDLL(ctypes.util.find_library('GL'))
    function = library.glGetProgramiv
    function.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.POINTER(ctypes.c_int)]
    function.restype = None
    return function


def compute_group_size(shader):
    # Query the linked shader, including its active preprocessing branches.
    # Dispatch tests must follow workgroup tuning without domain-specific guesses.
    size = (ctypes.c_int * 3)()
    gl_get_program_iv()(shader.glo, 0x8267, size)  # GL_COMPUTE_WORK_GROUP_SIZE
    assert all(value > 0 for value in size), tuple(size)
    return tuple(size)


def expand(root, path):
    source = (root / path).read_text(encoding="utf-8-sig")
    return re.sub(r'^\s*#include\s+"([^"]+)"\s*$',
                  lambda m: expand(root, m[1].lstrip("/")), source, flags=re.M)


def gl_source(root, entry, defines=None):
    source = expand(root, entry)
    for name, value in (defines or {}).items():
        source, count = re.subn(r'^\s*#define[ \t]+' + re.escape(name) + r'(?:[ \t]+[^\n]*)?$',
                                '#define ' + name + ' ' + str(value), source, flags=re.M)
        assert count, ('missing source option', name)
    source = re.sub(r'^\s*#version[^\n]*', '', source, flags=re.M)
    # Descriptor set numbers are Vulkan-only; binding numbers are unchanged.
    source = re.sub(r'\bset\s*=\s*\d+\s*,\s*', '', source)
    # ModernGL's uniform setter does not update uimage2D units on this driver.
    # Explicit GLSL image bindings avoid silent writes to the default unit 0.
    def image_binding(match):
        qualifiers, name = match[1], match[2]
        unit = int(name[8:]) if name.startswith('colorimg') else {'bloomAtlas':0, 'bloomBlur':1}[name]
        return f'layout(binding={unit}, {qualifiers}) uniform writeonly uimage2D {name}'
    source = re.sub(r'layout\((rgba32ui)\)\s+uniform\s+writeonly\s+uimage2D\s+(colorimg\d+)',
                    image_binding, source)
    return '#version 430 core\n#define MC_GL_NV_gpu_shader5 1\n' + source


def write_frame_camera(data, projection, view=None):
    if view is None:
        view = np.eye(4, dtype='f4')
    view = np.asarray(view, dtype='f4')
    projection = np.asarray(projection, dtype='f4')
    view_projection = projection @ view
    data[:64] = view.T.tobytes()
    data[64:128] = view_projection.T.tobytes()
    data[128:192] = view_projection.T.tobytes()
    data[192:256] = np.linalg.inv(view_projection).T.tobytes()
    struct.pack_into('4f', data, 384, projection[0, 0], projection[1, 1],
                     projection[0, 2], projection[1, 2])


def frame_state(width, height):
    data = bytearray(1024)
    projection = np.array([[1.2, 0., .001, 0.], [0., 1.7, -.002, 0.],
                           [0., 0., -1.0001, -.2], [0., 0., -1., 0.]], dtype='f4')
    write_frame_camera(data, projection)
    struct.pack_into('3f', data, 256, 0, 1, 0)
    for offset in (268, 284, 368, 372):
        struct.pack_into('f', data, offset, 1.0)
    struct.pack_into('f', data, 300, 2.0)
    struct.pack_into('2I2i', data, 336, width, height, 0, 3)
    struct.pack_into('2f', data, 356, 0.2, 0.4)
    return data


def tiled_indices(width, height):
    y, x = np.indices((height, width), dtype=np.uint32)
    return (((y >> 3) * ((width+7)//8) + (x >> 3)) * 64
            + (y & 7) * 8 + (x & 7)).ravel()


def timed_pair(ctx, runners, trials=31, repetitions=1, preparations=None):
    times = [[], []]
    # Warm both variants through the laptop GPU's idle-clock transition.
    deadline = time.perf_counter() + (0.5 if repetitions > 1 else 0.15)
    while time.perf_counter() < deadline:
        for index, run in enumerate(runners):
            if preparations: preparations[index]()
            run()
        ctx.finish()
    for trial in range(trials):
        for index in ([0, 1] if trial % 2 == 0 else [1, 0]):
            if preparations: preparations[index]()
            with ctx.query(time=True) as query:
                for _ in range(repetitions): runners[index]()
            times[index].append(query.elapsed / (1e6 * repetitions))
    result = {name: float(np.median(t)) for name, t in zip(('baseline_ms', 'current_ms'), times)}
    result['paired_speedup_median'] = float(np.median(np.array(times[0])/times[1]))
    result['p10_p90_ms'] = [np.percentile(t,[10,90]).tolist() for t in times]
    result['trials'] = trials
    result['dispatches_per_query'] = repetitions
    result['paired_ms'] = list(map(list, zip(*times)))
    return result


def bloom_scratch_size(tree, width, height):
    properties = tree / 'shaders.properties'
    if not properties.is_file():
        return width, height
    directive = re.search(r'^image\.bloomBlur\s*=([^\r\n]+)',
                          properties.read_text(encoding='utf-8-sig'), re.M)
    if directive is None:
        return width, height
    fields = directive[1].split()
    return tuple(max(1, int(extent * float(scale)))
                 for extent, scale in zip((width, height), fields[-2:]))


def dispatch_size(shader, source, width, height):
    relative = re.search(r'const vec2 workGroupsRender\s*=\s*vec2\(([^,]+),([^\)]+)\)', source)
    scale = tuple(map(float, relative.groups())) if relative else (1.0, 1.0)
    local = compute_group_size(shader)
    return tuple(ceil(extent * ratio / group)
                 for extent, ratio, group in zip((width, height), scale, local))


def bloom(ctx, trees, width, height):
    rng = np.random.default_rng(419)
    data = np.exp(rng.uniform(-4, 15, (height, width, 4))).astype('f4')
    # The pyramid has already sanitized L0. Include invalid values in a level
    # that both implementations actually send through the Gaussian kernel.
    if min(width, height) >= 4:
        data[height - (height >> 1), width - (width >> 1), :3] = [np.nan, np.inf, -np.inf]
    result = []
    full_size = (width, height)
    scratch_sizes = [bloom_scratch_size(tree, width, height) for tree in trees]
    for axis, entry in enumerate(('composite92.csh', 'composite93.csh')):
        srcname, dstname = ('bloomAtlas', 'bloomBlur') if axis == 0 else ('bloomBlur', 'bloomAtlas')
        outputs, resources, runners = [], [], []
        for tree, scratch_size in zip(trees, scratch_sizes):
            source = gl_source(tree, entry)
            shader = ctx.compute_shader(source)
            groups = dispatch_size(shader, source, width, height)
            scratch_data = data[height - scratch_size[1]:, width - scratch_size[0]:]
            src_size, dst_size = (full_size, scratch_size) if axis == 0 else (scratch_size, full_size)
            src = ctx.texture(src_size, 4, (data if axis == 0 else scratch_data).tobytes(), dtype='f4')
            output = ctx.texture(dst_size, 4, (scratch_data if axis == 0 else data).tobytes(), dtype='f4')
            resources.extend((shader, src, output))
            outputs.append(output)
            shader[srcname].value = 0
            shader[dstname].value = 1

            def run(shader=shader, src=src, output=output, groups=groups):
                src.bind_to_image(0, read=True, write=False)
                output.bind_to_image(1, read=False, write=True)
                shader.run(*groups)
                ctx.memory_barrier()

            runners.append(run)
        timing = timed_pair(ctx, runners)
        images = [np.frombuffer(o.read(), dtype='f4').reshape(o.height, o.width, 4) for o in outputs]
        start_level = 1 if axis == 0 and any(size != full_size for size in scratch_sizes) else 0
        error = 0.0
        for level in range(start_level, 9):
            lw, lh = width >> (level + 1), height >> (level + 1)
            if lw == 0 or lh == 0:
                continue
            ax, ay = width - (width >> level), height - (height >> level)
            levels = []
            for image in images:
                x, y = ax - (width - image.shape[1]), ay - (height - image.shape[0])
                levels.append(image[y:y+lh, x:x+lw, :3])
            av, bv = levels
            assert np.isfinite(bv).all()
            error = max(error, float(np.max(np.abs(av-bv) / np.maximum(1.0, np.abs(av)))))
        assert error < 3e-6, error
        row = {'entry': entry, **timing, 'max_scaled_error': float(error)}
        result.append(row); print(json.dumps(row), flush=True)
        for resource in resources: resource.release()
    return result


def render_legacy_meter_input(ctx, tree, atlas):
    program = ctx.program(vertex_shader='''#version 430 core
        void main() {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
            gl_Position = vec4(2.0 * p - 1.0, 0.0, 1.0);
        }''', fragment_shader=gl_source(tree, 'composite98.fsh'))
    program['colortex0'].value = 0
    program['bloomAtlas_Sampler'].value = 0
    atlas.use(0)
    color = ctx.texture(atlas.size, 4, dtype='f4')
    bloom = ctx.texture(atlas.size, 4, dtype='f4')
    bloom.filter = (moderngl.LINEAR, moderngl.LINEAR)
    bloom.repeat_x = bloom.repeat_y = False
    frame = ctx.buffer(frame_state(*atlas.size))
    frame.bind_to_storage_buffer(1)
    framebuffer = ctx.framebuffer([color, bloom])
    framebuffer.use()
    vao = ctx.vertex_array(program, [])
    vao.render(vertices=3)
    ctx.finish()
    for resource in (vao, framebuffer, frame, color, program): resource.release()
    return bloom


def exposure(ctx, trees):
    width, height = 257, 145
    rng = np.random.default_rng(728)
    data = np.exp(rng.uniform(-8, 8, (height, width, 3))).astype('f4')
    src = ctx.texture((width, height), 3, data.tobytes(), dtype='f4')
    src.filter = (moderngl.LINEAR, moderngl.LINEAR); src.use(0)
    shaders = [ctx.compute_shader(gl_source(tree, 'composite99.csh')) for tree in trees]
    legacy = [tree for tree, shader in zip(trees, shaders) if 'colortex1' in shader]
    mixed_sources = bool(legacy) and len(legacy) < len(shaders)
    legacy_input = render_legacy_meter_input(ctx, legacy[0], src) if mixed_sources else src
    legacy_input.use(1)
    buffers = [ctx.buffer(frame_state(width, height)) for _ in trees]
    runners = []
    for shader, buffer in zip(shaders, buffers):
        if 'colortex1' in shader:
            shader['colortex1'].value = 1
        if 'bloomAtlas_Sampler' in shader:
            shader['bloomAtlas_Sampler'].value = 0
        for name, value in dict(frameCounter=1, frameTimeCounter=2.125,
                rainStrength=0.7, wetness=0.8, viewWidth=float(width), viewHeight=float(height),
                sunPosition=(1., 2., 3.)).items():
            shader[name].value = value
        shader['gbufferModelViewInverse'].write(np.eye(4, dtype='f4').tobytes())
        def run(shader=shader, buffer=buffer):
            buffer.bind_to_storage_buffer(1); shader.run(1); ctx.memory_barrier()
        runners.append(run)
    timing = timed_pair(ctx, runners)
    # Reset after timing: adaptation state must match before numerical checks.
    results = []
    for buffer, run in zip(buffers, runners):
        buffer.write(frame_state(width, height)); run()
        results.append(np.frombuffer(buffer.read(), dtype='f4').copy())
    offsets = [268, 284, 368, 372]
    error = max(abs(results[0][i//4]-results[1][i//4]) / max(1e-6, abs(results[0][i//4])) for i in offsets)
    assert error < 2e-4, float(error)
    retention = 2 ** (-0.09016844 * 0.125)
    assert abs(results[1][356//4] - (0.7 + (0.2-0.7)*retention)) < 2e-7
    assert abs(results[1][360//4] - (0.8 + (0.4-0.8)*retention)) < 2e-7
    row = {'entry': 'composite99.csh', **timing, 'exposure_relative_error': float(error),
           'wetness_exponential_response': 'passed'}
    print(json.dumps(row), flush=True)
    for resource in shaders + buffers + [src]: resource.release()
    if mixed_sources: legacy_input.release()
    return row


def auxiliary_math(ctx, trees):
    count=65536
    fixture=ROOT/'temp/allpass/post_math.csh'
    fixture.write_text('''#version 430 core
#define main unusedCacheTemporalMain
#include "/post/temporal_radiance_cache.glsl"
#undef main
#include "/lib/post_processing/tonemap.glsl"
layout(std430,binding=7) buffer TestOutput { vec4 values[]; } testOutput;
layout(std430,binding=8) readonly buffer TestInput { vec4 values[]; } testInput;
RadianceCache testCache(float value, vec3 direction) {
    RadianceCache a=emptyCache();
    a.nEff=1.0;
    a.updateCount=1u;
#ifdef DIRT_RT_RC_MOMENTS_GLSL
    accumulateRcIncident(a.moments,vec3(value),direction);
#else
    a.maxent=radiance_to_rgb_maxent(vec3(value),direction);
#endif
    return a;
}
vec2 testRedMoments(RadianceCache a) {
#ifdef DIRT_RT_RC_MOMENTS_GLSL
    return vec2(a.moments.energy.r,a.moments.vx.r);
#else
    return a.maxent.maxentR.wx;
#endif
}
void main() {
    if (gl_GlobalInvocationID.z != 0u) return;
    uint i=gl_GlobalInvocationID.x+gl_GlobalInvocationID.y*256u
        +gl_GlobalInvocationID.z*256u*256u;
    RadianceCache a=testCache(1.0,vec3(1,0,0));
    RadianceCache b=testCache(3.0,vec3(-1,0,0));
    RadianceCache r=smoothTemporalRadiance(a,b);
    RadianceCache first=smoothTemporalRadiance(a,emptyCache());
    RadianceCache black=testCache(0.0,vec3(0,1,0));
    RadianceCache dark=smoothTemporalRadiance(black,black);
    RadianceCache fading=smoothTemporalRadiance(black,a);
    testOutput.values[3u*i]=vec4(testRedMoments(r),testRedMoments(first).x,r.updateCount);
    testOutput.values[3u*i+1u]=vec4(dark.nEff,testRedMoments(dark).x,
        testRedMoments(fading).x,r.nEff);
    testOutput.values[3u*i+2u]=vec4(TonyMcMapface_Tiny(
        apply_shadow_toe(testInput.values[i].rgb,EXPOSURE_CURVE_K)),1);
}
''',encoding='utf-8')
    rng=np.random.default_rng(387)
    hdr=np.exp(rng.uniform(-15,18,(count,4))).astype('f4')
    src=ctx.buffer(hdr.tobytes());src.bind_to_storage_buffer(8)
    outputs=[]
    for tree in trees:
        shader=ctx.compute_shader(gl_source(tree,fixture))
        dst=ctx.buffer(reserve=count*3*16);dst.bind_to_storage_buffer(7)
        # The production cache pass has a 4x4x4 local workgroup.
        shader.run(64,64,1);ctx.memory_barrier()
        # The fixture rejects the other three z slices before any SSBO access.
        outputs.append(np.frombuffer(dst.read(),dtype='f4').reshape(count,3,4).copy())
        shader.release();dst.release()
    a,b=outputs
    assert np.all(b[:,0] == [2,-1,1,2])
    assert np.all(b[:,1] == [2,0,0.5,2])
    np.testing.assert_array_equal(a[:,:2], b[:,:2])
    tone_error=float(np.max(np.abs(a[:,2]-b[:,2])))
    assert tone_error<3e-6
    src.release()
    row={'cases':count,'cache_ema_first_black_and_normalization':'passed',
         'tonemap_max_absolute_error':tone_error}
    print(json.dumps(row),flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--width', type=int, default=257)
    parser.add_argument('--height', type=int, default=145)
    parser.add_argument('--label', default='allpass', help='Report directory beneath temp/')
    args = parser.parse_args()
    if args.width < 1 or args.height < 1:
        parser.error('image dimensions must be positive')
    if not (args.baseline_dir/'lib/settings.glsl').is_file():
        parser.error('--baseline-dir must point to a complete pre-edit shader tree')
    output = (ROOT/'temp'/args.label).resolve()
    if not output.is_relative_to((ROOT/'temp').resolve()): parser.error('label must stay under temp/')
    output.mkdir(parents=True, exist_ok=True)
    (ROOT/'temp/allpass').mkdir(parents=True, exist_ok=True)  # temporary GLSL fixtures
    ctx = moderngl.create_standalone_context(require=430)
    trees = [args.baseline_dir.resolve(), ROOT/'shaders']
    started = time.time()
    report = {'renderer': ctx.info['GL_RENDERER'], 'size': [args.width, args.height],
              'baseline_dir': str(trees[0]),
              'bloom': bloom(ctx, trees, args.width, args.height),
              'exposure': exposure(ctx, trees),
              'auxiliary_math': auxiliary_math(ctx, trees)}
    report['elapsed_seconds'] = time.time()-started
    (output/f'gpu_{args.width}x{args.height}.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
