"""Trace production result-chain uncertainty and diagnostic display on OpenGL.

Synthetic fixtures exercise HDR, low-light, unknown donors and depth edges.
These checks do not substitute for a readback of the user's Minecraft frame.
"""
from pathlib import Path
import argparse
import json
import re

import moderngl
import numpy as np

import audit_post_pipeline as audit
import benchmark_spatial_chain as bench

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / 'shaders'


def spatial_cases(ctx):
    rng = np.random.default_rng(261006)
    width, height = 129, 97
    frame, geometry, _, _ = bench.fixture(width, height, 'coherent')
    geometry[..., 3] = audit.half_words(np.broadcast_to(
        np.array([1., 16.]), (height, width, 2)))[..., 0]
    valid = geometry[..., 0].view('f4') >= 0
    rows = []
    for name in ('hdr', 'low_light', 'unknown_donors', 'saturated'):
        values = np.zeros((height, width, 8), dtype='f4')
        energy = np.exp(rng.uniform(-15, 11, (height, width)))
        if name == 'low_light':
            energy = np.exp(rng.uniform(-17, -8, (height, width)))
        direction = rng.normal(size=(height, width, 3))
        direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
        values[..., :3] = direction * energy[..., None] * .8
        values[..., 3] = energy
        values[..., 6] = np.sqrt(energy)
        if name == 'unknown_donors':
            values[rng.random((height, width)) < .5, 6] = -2.
        if name == 'saturated':
            values[..., 6] = 65504.
        values[..., 7] = geometry[..., 0].view('f4')
        signal = audit.half_words(values)
        chain = bench.SpatialChain(ctx, TREE, 'diffuse', 6, width, height,
                                   (frame, geometry, signal, signal))
        try:
            chain.prepare()
            chain.frame.bind_to_storage_buffer(1)
            chain.geometry.use(0)
            if chain.debug:
                chain.debug.bind_to_storage_buffer(6)
            previous = signal.view('<f2').reshape(height, width, 8)[..., 6]
            stages = []
            for index, (shader, groups) in enumerate(zip(chain.shaders, chain.groups)):
                chain.proposal[index % 2].use(1)
                chain.proposal[1-index % 2].bind_to_image(chain.outputs[index],
                                                        read=False, write=True)
                ctx.memory_barrier(bench.IRIS_BARRIER)
                shader.run(*groups)
                ctx.memory_barrier(bench.IRIS_BARRIER)
                current = np.frombuffer(chain.proposal[1-index % 2].read(),
                    dtype='<f2').reshape(height, width, 8)[..., 6].copy()
                lost = valid & (previous >= 0) & (current == -2)
                assert not lost.any(), (name, index, int(lost.sum()))
                assert np.isfinite(current).all(), (name, index, 'nonfinite sigma')
                stages.append(dict(entry=chain.entries[index],
                    unknown=int(np.sum(valid & (current == -2))),
                    known_to_unknown=int(lost.sum()),
                    maximum=float(current[valid].max())))
                previous = current
            rows.append(dict(case=name, stages=stages))
        finally:
            chain.release()
    return rows


def display_colors(ctx):
    colors = np.array([[0, 0, .5, 1], [.35, .35, .35, 1],
                       [1, 0, 1, 1]], dtype='f4')
    source = '''#version 430 core
layout(local_size_x=1) in;
layout(std430,binding=0) readonly buffer InputData { vec4 colors[]; };
layout(std430,binding=1) writeonly buffer OutputData { vec4 result[]; };
''' + audit.expand(TREE, 'lib/post_processing/tonemap.glsl') + '''
void main() {
    uint p=gl_GlobalInvocationID.x;
    uint category=p%3u;
    float exposure=exp2(float(p/3u)*2.0);
    vec3 mapped=TonyMcMapface_Tiny(apply_shadow_toe(colors[category].rgb*exposure,0.0));
    result[p]=vec4(linear_to_srgb(mapped),exposure);
}
'''
    shader = ctx.compute_shader(source)
    src, dst = ctx.buffer(colors.tobytes()), ctx.buffer(reserve=12*16)
    try:
        src.bind_to_storage_buffer(0)
        dst.bind_to_storage_buffer(1)
        shader.run(12)
        ctx.memory_barrier()
        result = np.frombuffer(dst.read(), dtype='f4').reshape(-1, 4)
        return [dict(exposure=float(row[3]), state=('zero_variance', 'unknown',
                     'invalid')[index % 3], rgb8=np.rint(row[:3]*255).astype(int).tolist())
                for index, row in enumerate(result)]
    finally:
        shader.release()
        src.release()
        dst.release()


def gate_seed(ctx, expect_recovered):
    # Invoke the actual diffuse gate resolve with an independent current
    # packet, no history, and a gate that has recovered observation sigma.
    width, height = 17, 19
    stride = ((width+7)//8)*((height+7)//8)*64
    frame = ctx.buffer(audit.frame_state(width, height))
    buffers = {binding: ctx.buffer(reserve=stride*16*planes)
               for binding, planes in ((0,6),(2,8),(6,2))}
    source = audit.gl_source(TREE, 'composite54.csh')
    if not expect_recovered:
        # Reproduce only the pre-fix selection using today's same production
        # resolve. Other source, packing and dispatch operations stay identical.
        source = source.replace('denoiserGateObservationSigmaForRawEstimate(gateCurrent)',
                                'gateCurrent.CoCg.y')
    setup_source = re.sub(r'\bvoid main\s*\(\s*\)', 'void unusedResolve()', source)
    setup_source += '''
uniform float probeHistorySamples;
void main() {
    uvec2 p=gl_GlobalInvocationID.xy;
    if(any(greaterThanEqual(p,resolution_global)))return;
    MaxEntEncoding raw;
    raw.maxEntY=vec4(0,0,1,2);raw.CoCg=vec2(0);
    writeDiffuseLightRT(p,raw,2.0);
    if(probeHistorySamples>0.0) {
        writeDiffuseSwap(p,raw,probeHistorySamples,2.0);
        writeDiffuseDenoisedReprojection(p,raw.maxEntY,raw.CoCg,0.5,1.0,1.0);
    } else {
        writeDiffuseSwap(p,init_maxent(),0.0,0.0);
        writeDiffuseDenoisedReprojectionInvalid(p);
    }
    geomBuffer.data[addr(0u,p)]=uvec4(encodeNormalU(vec3(0,0,1)),0,0,floatBitsToUint(5.0));
    writeDiffuseSurface(p,vec3(0,0,1),vec3(0,0,1),5.0,vec3(1),1.0,vec3(0),1.0);
}
'''
    setup = ctx.compute_shader(setup_source)
    shader = ctx.compute_shader(source)
    values = np.zeros((height, width, 8), dtype='f4')
    values[..., 2:4] = [1., 2.]
    values[..., 6:8] = [.5, 5.]
    pairs = np.array([[3., -2.], [3., 7.], [-2., 7.], [-2., -2.], [3., 0.]])
    values[..., 4:6] = pairs[np.arange(width) % len(pairs)][None]
    gate = ctx.texture((width,height),4,audit.half_words(values).tobytes(),dtype='u4')
    output = ctx.texture((width,height),4,dtype='u4')
    try:
        frame.bind_to_storage_buffer(1)
        for binding, buffer in buffers.items():
            buffer.clear()
            buffer.bind_to_storage_buffer(binding)
        shader['colortex5'].value = 5
        gate.use(5)
        output.bind_to_image(4, read=False, write=True)
        cases = []
        for history_samples in (0.,16.):
            setup['probeHistorySamples'].value = history_samples
            setup.run((width+15)//16,(height+15)//16)
            ctx.memory_barrier()
            shader.run((width+15)//16,(height+15)//16)
            ctx.memory_barrier()
            result = np.frombuffer(output.read(),dtype='<f2').reshape(height,width,8)
            expected = np.array([3. if expect_recovered else -2., 7., 7., -2., 0.])
            expected[expected >= 0] /= np.sqrt(history_samples+1.)
            expected = expected.astype('<f2')
            np.testing.assert_array_equal(result[..., 6],
                np.broadcast_to(expected[np.arange(width) % len(pairs)],(height,width)))
            np.testing.assert_array_equal(result[..., 2:4], values[..., 2:4])
            cases.append(dict(history_samples=history_samples,
                              main_seed_sigma=float(result[0,0,6])))
        return dict(filtered_observation_sigma=3., original_sigma=-2.,
                    cases=cases, known_center_and_zero_sigma_preserved=True)
    finally:
        for resource in [setup,shader,gate,output,frame,*buffers.values()]:
            resource.release()


def diagnostic_display(ctx):
    vertex = '''#version 430 core
out vec2 texCoord;
void main() {
 vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 texCoord=p;gl_Position=vec4(p*2.0-1.0,0,1);
}
'''
    colors = np.array([[[0,0,.5,1],[.35,.35,.35,1],[1,0,1,1]]],dtype='f4')
    source_texture = ctx.texture((3,1),4,colors.tobytes(),dtype='f4')
    frame_bytes = audit.frame_state(3,1)
    # Exposure differs greatly from unity; the diagnostic must ignore it.
    import struct
    struct.pack_into('f',frame_bytes,268,64.)
    frame = ctx.buffer(frame_bytes)
    frame.bind_to_storage_buffer(1)
    rows = []
    try:
        for view in (24,25,27,37,38,42):
            composite = ctx.program(vertex_shader=vertex,
                fragment_shader=audit.gl_source(TREE,'composite82.fsh',{'DEBUG_VIEW':view}))
            final = ctx.program(vertex_shader=vertex,
                fragment_shader=audit.gl_source(TREE,'composite98.fsh',{'DEBUG_VIEW':view}))
            textures = [ctx.texture((3,1),4,dtype='f4') for _ in range(3)]
            framebuffer = ctx.framebuffer([textures[0]])
            final_buffer = ctx.framebuffer(textures[1:])
            arrays = [ctx.vertex_array(program,[]) for program in (composite,final)]
            try:
                composite['colortex0'].value=0
                source_texture.use(0)
                framebuffer.use()
                arrays[0].render(vertices=3)
                intermediate=np.frombuffer(textures[0].read(),dtype='f4').reshape(1,3,4)
                np.testing.assert_allclose(intermediate,colors,atol=1e-7)
                final['colortex0'].value=0
                textures[0].use(0)
                final_buffer.use()
                arrays[1].render(vertices=3)
                actual=np.frombuffer(textures[1].read(),dtype='f4').reshape(1,3,4)
                rgb=colors[...,:3]
                expected=np.where(rgb<=.0031308,rgb*12.92,1.055*rgb**(1/2.4)-.055)
                np.testing.assert_allclose(actual[...,:3],expected,atol=2e-6)
                rows.append(dict(view=view,unknown_rgb8=np.rint(actual[0,1,:3]*255).astype(int).tolist()))
            finally:
                for resource in [*arrays,framebuffer,final_buffer,*textures,composite,final]:
                    resource.release()
    finally:
        frame.release()
        source_texture.release()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT/'temp/variance_bug_20261006')
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    ctx = moderngl.create_standalone_context(require=430)
    try:
        report = dict(gpu=ctx.info['GL_RENDERER'],
                      result_chain=spatial_cases(ctx),
                      recovered_gate_observation=gate_seed(ctx,not args.baseline),
                      diagnostic_through_tonemap=display_colors(ctx),
                      diagnostic_display=diagnostic_display(ctx),
                      limitation='Synthetic inputs; no in-game frame readback.')
        (output/'filtered_variance.json').write_text(json.dumps(report, indent=2),
                                                     encoding='utf8')
        print(json.dumps(dict(gpu=report['gpu'],
            recovered_gate_observation=report['recovered_gate_observation'],
            spatial_cases=len(report['result_chain']),
            known_to_unknown=sum(stage['known_to_unknown'] for case in report['result_chain']
                                 for stage in case['stages']),
            diagnostic_views=len(report['diagnostic_display']),
            report=str(output/'filtered_variance.json')),indent=2),flush=True)
    finally:
        ctx.release()


if __name__ == '__main__':
    main()
