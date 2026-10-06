"""Exercise the single-stream denoiser on the actual OpenGL driver.

Checks the linked two-input/one-output spatial ABI, both domain adapters,
constant chroma, unknown variance, edge workgroups, temporal response bounds,
and exact publication of the final spatial estimator by production resolve.
This changes the algorithm: equality with the former dual stream is not required.
"""
from pathlib import Path
import argparse
import json
import struct
import tempfile

import moderngl
import numpy as np

import audit_post_pipeline as audit
import benchmark_spatial_chain as bench

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / 'shaders'
OUT = ROOT / 'temp/single_stream_20260914'


def architecture(ctx):
    result_filter = (TREE / 'lib/lighting/denoiser/result/filter.glsl').read_text(
        encoding='utf8')
    gate_filter = (TREE / 'lib/lighting/denoiser/gate/filter.glsl').read_text(
        encoding='utf8')
    gate_kernel = (TREE / 'lib/lighting/denoiser/gate/large.glsl').read_text(
        encoding='utf8')
    gate_constants = (TREE / 'lib/lighting/denoiser/gate/constants.glsl').read_text(
        encoding='utf8')
    assert 'MAXENT_RESULT_CORRELATION' in result_filter
    assert 'MAXENT_GATE_POST_OVERLAP_CORRELATION' not in result_filter
    assert 'MAXENT_GATE_POST_OVERLAP_CORRELATION' in gate_filter
    assert 'MAXENT_RESULT_CORRELATION' not in gate_filter
    assert not (TREE / 'lib/lighting/denoiser/gate/small.glsl').exists()
    assert 'DENOISER_GATE_NRD_SPECIAL_8[8]' in gate_kernel
    assert 'exp(-0.66 * kernelTap.z * kernelTap.z)' in gate_kernel
    assert 'denoiserGateRotationAngle(pixel)' in gate_kernel
    assert 'frameIndex * 0x27d4eb2du' in gate_kernel
    assert 'uint(MAXENT_GATE_STAGE + 1) * 0xc2b2ae35u' in gate_kernel
    assert 'MAXENT_GATE_BASE_RADIUS_PIXELS = 12.6' in gate_constants

    stages = {
        51: ('gate', 8), 52: ('gate', 8), 53: ('gate', 8),
        55: ('result', 16), 56: ('result', 16), 57: ('result', 16),
        58: ('result', 8), 59: ('result', 8), 60: ('result', 8),
        66: ('gate', 8), 67: ('gate', 8), 68: ('gate', 8),
        70: ('result', 16), 71: ('result', 16), 72: ('result', 16),
        73: ('result', 8), 74: ('result', 8), 75: ('result', 8),
    }
    expected_gate_config = {
        51: (0, '1.0'), 52: (1, '1.0'), 53: (2, '2.0'),
        66: (0, '1.0'), 67: (1, '1.0'), 68: (2, '2.0'),
    }
    for stage, (kind, expected_group) in stages.items():
        entry = (TREE / f'composite{stage}.csh').read_text(encoding='utf8')
        if kind == 'gate':
            expected_stage, expected_radius = expected_gate_config[stage]
            assert f'#define MAXENT_GATE_STAGE {expected_stage}' in entry
            assert f'#define MAXENT_GATE_RADIUS_SCALE {expected_radius}' in entry
        source = audit.gl_source(TREE, f'composite{stage}.csh')
        assert ('DenoiserGateAccumulator' in source) == (kind == 'gate')
        assert ('DenoiserResultAccumulator' in source) == (kind == 'result')
        shader = ctx.compute_shader(source)
        try:
            group = audit.compute_group_size(shader)
            assert group == (expected_group, expected_group, 1), (stage, group)
        finally:
            shader.release()
    return {
        'separate_gate_and_result_sources': 'passed',
        'gate_schedule': 'NRD g_Special8 at radius scales 1/1/2 (8x8)',
        'result_schedule': 'small16x3/large8x3',
        'correlation_namespaces_isolated': 'passed',
    }


def spatial(ctx):
    rows = []
    for size in ((1, 1), (17, 19), (37, 23)):
        width, height = size
        frame, geometry, signal, _ = bench.fixture(width, height, 'coherent')
        # A constant field must preserve all six lighting components, including
        # nonzero signed chroma. Unknown sigma must not invalidate the light.
        values = np.broadcast_to(np.array([0.0, 0.0, 0.5, 2.0,
            0.125, -0.25, -2.0, 5.0], dtype='f4'), (height, width, 8)).copy()
        signal = audit.half_words(values)
        geometry[..., 0] = np.float32(5.0).view('u4')
        if width > 1:
            geometry[0, 0, 0] = np.float32(-1.0).view('u4')
        inputs = frame, geometry, signal, signal
        chains = [bench.SpatialChain(ctx, TREE, domain, 6, width, height, inputs)
                  for domain in ('diffuse', 'reflection')]
        try:
            outputs = []
            for chain in chains:
                assert chain.single_stream and not chain.scratch and not chain.buffer
                for shader in chain.shaders:
                    inputs = sorted(n for n in shader if n.startswith('colortex'))
                    writes = sorted(n for n in shader if n.startswith('colorimg'))
                    assert len(inputs) == 2 and 'colortex3' in inputs, inputs
                    assert len(writes) == 1, writes
                    assert not any('bloom' in n for n in shader)
                chain.prepare()
                chain.run()
                result = chain.read_outputs()['signal']
                decoded = result.view('f2').astype('f4').reshape(-1, 8)
                assert np.all(np.isfinite(decoded))
                valid = decoded[:, 6] != -1.0
                assert valid.sum() == width * height - int(width > 1)
                assert np.all(decoded[valid, 6] == -2.0)
                np.testing.assert_allclose(decoded[valid, :6],
                    np.broadcast_to(values[0, 0, :6], (valid.sum(), 6)), atol=0.001, rtol=0)
                outputs.append(result)
            np.testing.assert_array_equal(*outputs)
            rows.append({'size': size, 'linked_spatial_abi': 'two inputs, one output',
                         'constant_chroma_unknown_sigma_and_domain_parity': 'passed'})
        finally:
            for chain in chains:
                chain.release()
    return rows


def gate_spatial(ctx):
    shaders = [[ctx.compute_shader(audit.gl_source(TREE, f'composite{s}.csh'))
                for s in stages] for stages in ((51, 52, 53), (66, 67, 68))]
    rows = []
    try:
        for width, height in ((1, 1), (17, 19), (96, 80)):
            state, geometry, _, _ = bench.fixture(width, height, 'coherent')
            geometry[..., 0] = np.float32(5.0).view('u4')
            if width > 1:
                geometry[0, 0, 0] = np.float32(-1.0).view('u4')
            frame = ctx.buffer(state)
            textures = {3: ctx.texture((width, height), 4, geometry.tobytes(), dtype='u4'),
                        4: ctx.texture((width, height), 4, dtype='u4'),
                        5: ctx.texture((width, height), 4, dtype='u4')}
            try:
                frame.bind_to_storage_buffer(1)
                for unit, texture in textures.items():
                    texture.use(unit)
                    if unit != 3:
                        texture.bind_to_image(unit, read=True, write=True)
                for sigma in (-2., 2.):
                    values = np.broadcast_to(np.array([0., 0., .5, 2.,
                        sigma, sigma, sigma, 5.], dtype='f4'), (height, width, 8))
                    initial = audit.half_words(values).tobytes()
                    for frame_id in (0, 1, 2147483647):
                        struct.pack_into('i', state, 348, frame_id)
                        frame.write(state)
                        outputs = []
                        for chain, final_unit in zip(shaders, (5, 4)):
                            textures[4].write(initial)
                            textures[5].write(initial)
                            for shader in chain:
                                for unit in (3, 4, 5):
                                    name = f'colortex{unit}'
                                    if name in shader:
                                        shader[name].value = unit
                                shader.run((width+7)//8, (height+7)//8)
                                ctx.memory_barrier()
                            result = textures[final_unit].read()
                            decoded = np.frombuffer(result, dtype='f2').astype('f4').reshape(-1, 8)
                            assert np.all(np.isfinite(decoded))
                            valid = decoded[:, 6] != -1.
                            assert valid.sum() == width*height - int(width > 1)
                            np.testing.assert_allclose(decoded[valid, :4],
                                np.broadcast_to(values[0, 0, :4], (valid.sum(), 4)),
                                atol=.001, rtol=0)
                            np.testing.assert_array_equal(decoded[valid, 4:6],
                                np.full((valid.sum(), 2), sigma))
                            if sigma < 0:
                                assert np.all(decoded[valid, 6] == -2.)
                            else:
                                assert np.all((decoded[valid, 6] > 0)
                                              & (decoded[valid, 6] <= sigma))
                            outputs.append(result)
                        assert outputs[0] == outputs[1], ('gate domain mismatch', frame_id)
                rows.append(dict(size=[width, height],
                    constant_light_observation_sigma_unknown_sigma_invalid_geometry_and_domain_parity='passed',
                    frame_ids=[0, 1, 2147483647]))
            finally:
                frame.release()
                for texture in textures.values():
                    texture.release()
    finally:
        for chain in shaders:
            for shader in chain:
                shader.release()
    return rows


def response(ctx):
    # Compile the production function, rather than a Python copy of its curve.
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        source = Path(temporary) / 'response.csh'
        source.write_text('''#version 430 core
layout(local_size_x=1) in;
#include "/lib/common.glsl"
#undef MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE
#define MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE 0.001
#include "/lib/lighting/denoiser/temporal_response.glsl"
layout(std430, binding=7) buffer TestOutput { vec4 values[]; } testOutput;
void main() {
    uint i=gl_GlobalInvocationID.x;
    float diagnostic;
    vec4 h=vec4(0,0,0,1);
    vec4 d=vec4(0,0,0,1.0+float(i));
    float a=maxentTemporalResponseAlpha(0.0,d,0.1,h,0.1,99.0,diagnostic);
    float missing=maxentTemporalResponseAlpha(0.0,d,-2.0,h,0.1,99.0,diagnostic);
    float rejected=maxentTemporalResponseAlpha(1.0,d,0.1,h,0.1,99.0,diagnostic);
    float warmup=maxentTemporalAccumulationAlpha(0.0,float(i));
    testOutput.values[i]=vec4(a,missing,rejected,warmup);
}
''', encoding='utf8')
        shader = ctx.compute_shader(audit.gl_source(TREE, source))
        zero_source = Path(temporary) / 'response_zero.csh'
        zero_source.write_text('''#version 430 core
layout(local_size_x=1) in;
#include "/lib/common.glsl"
#undef MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE
#define MAXENT_TEMPORAL_RESPONSE_DISTANCE_SCALE 0.0
#include "/lib/lighting/denoiser/temporal_response.glsl"
layout(std430, binding=7) buffer TestOutput { vec4 values[]; } testOutput;
void main() {
    uint i=gl_GlobalInvocationID.x;
    float diagnostic;
    float n=1.0+float(i);
    vec4 h=vec4(0,0,0,0.25+float(i));
    vec4 c=vec4(0,0,0,128.0-float(i));
    float alpha=maxentTemporalResponseAlpha(0.0,c,0.01+float(i),
        h,4.0,n,diagnostic);
    float beta=statisticsIncrementalCurrentWeight(n);
    testOutput.values[i]=vec4(alpha,beta,
        statisticsKishUpdateEffectiveSampleCount(n,beta),n+1.0);
}
''', encoding='utf8')
        zero_shader = ctx.compute_shader(audit.gl_source(TREE, zero_source))
    buffer = ctx.buffer(reserve=128 * 16)
    zero_buffer = ctx.buffer(reserve=128 * 16)
    try:
        buffer.bind_to_storage_buffer(7)
        shader.run(128)
        ctx.memory_barrier()
        values = np.frombuffer(buffer.read(), dtype='f4').reshape(-1,4)
        assert np.all(np.isfinite(values)) and np.all((values > 0.0) & (values <= 1))
        assert abs(values[0, 0] - 0.01) < 1e-6
        assert np.all(np.diff(values[:,0]) >= 0)
        assert values[-1,0] > values[0,0]
        np.testing.assert_allclose(values[:, 1], 0.01, atol=1e-6)
        np.testing.assert_array_equal(values[:, 2], 1.0)
        assert values[0, 3] == 1 and values[1, 3] == 0.5
        zero_buffer.bind_to_storage_buffer(7)
        zero_shader.run(128)
        ctx.memory_barrier()
        zero_values = np.frombuffer(zero_buffer.read(), dtype='f4').reshape(-1, 4)
        np.testing.assert_array_equal(zero_values[:, 0], zero_values[:, 1],
            err_msg='distance scale zero did not reduce alpha exactly to beta')
        np.testing.assert_allclose(zero_values[:, 2], zero_values[:, 3],
            rtol=2e-6, atol=2e-6,
            err_msg='incremental beta and Kish N_eff update disagree')
        return {'bounds_monotonicity_unknown_sigma_disocclusion_warmup_zero_scale_identity_and_kish_increment': 'passed'}
    finally:
        shader.release()
        zero_shader.release()
        buffer.release()
        zero_buffer.release()


def pipeline(ctx, width, height, debug_view):
    captured = {}
    audit.denoiser_chain(ctx, [TREE], width, height, debug_view=debug_view,
        capture_sink=lambda tree, key, data: captured.__setitem__(key, data))
    stride = ((width + 7) // 8) * ((height + 7) // 8) * 64
    indices = audit.tiled_indices(width, height)
    def image(key):
        return np.frombuffer(captured[key], dtype='u4').reshape(-1, 4)
    def plane(binding, number):
        return image(f'final/buffer{binding}').reshape(-1, stride, 4)[number, indices]
    frame_id = np.frombuffer(audit.frame_state(width, height), dtype='i4')[348 // 4]
    # Gate CoCg.x filters the N=1 observation-variance scale. CoCg.y preserves
    # the unfiltered center V_mc for the subsequent temporal variance mix.
    for domain, gate_keys, main_key, binding, raw_plane, count_half in (
            ('diffuse', ('composite50.csh/color4', 'composite51.csh/color5',
                         'composite52.csh/color4', 'composite53.csh/color5'),
             'composite54.csh/color4', 2, 1, 6),
            ('reflection', ('composite65.csh/color5', 'composite66.csh/color4',
                            'composite67.csh/color5', 'composite68.csh/color4'),
             'composite69.csh/color5', 3, 2, 7)):
        gate_halves = [image(key).view('<f2').reshape(-1, 8)
                       for key in gate_keys]
        observation_sigma = gate_halves[0][:, 4]
        raw_words = plane(binding, raw_plane)
        raw_halves = raw_words.view('<f2').reshape(-1, 8)
        valid = (observation_sigma >= 0.0) \
            & (gate_halves[0][:, 6] != -1.0) \
            & (raw_halves[:, count_half] >= 1.0)
        assert valid.any(), (domain, 'no known gate observation variance')
        np.testing.assert_array_equal(gate_halves[0][:, 5], observation_sigma)
        for values in gate_halves[1:]:
            np.testing.assert_array_equal(values[:, 5], observation_sigma,
                err_msg=f'{domain}: lost original center V_mc metadata')
        main_words = image(main_key)
        main_halves = main_words.view('<f2').reshape(-1, 8)
        assert np.all(np.isfinite(main_halves[valid, 6]))
        assert np.all(main_halves[valid, 6] >= -2.0)
        np.testing.assert_array_equal(main_words[valid, :3],
            raw_words[valid, :3],
            err_msg=f'{domain}: main input is not the accepted raw state')

    for domain, key, binding, output_plane, history_plane in (
            ('diffuse', 'composite60.csh/color4', 2, 3, 6 + (int(frame_id) & 1)),
            ('reflection', 'composite75.csh/color5', 3, 0, 3)):
        final = image(key)
        sigma = final[:, 3].copy().view('f2').reshape(-1, 2)[:, 0]
        valid = sigma != -1.0
        assert valid.any() and (~valid).any()
        assert np.any(final[valid, 2] != 0), (domain, 'lost chroma')
        for number in (output_plane, history_plane):
            published = plane(binding, number)
            np.testing.assert_array_equal(published[valid, :3], final[valid, :3],
                err_msg=f'{domain}: final output was blended again or chroma was lost')
            if number == history_plane:
                np.testing.assert_array_equal(published[valid, 3] & 0xffff,
                                              final[valid, 3] & 0xffff)
        for raw_plane in ((1,) if domain == 'diffuse' else (1, 2)):
            assert not np.any(plane(binding, raw_plane)[~valid]), (domain, 'stale invalid history')
        assert not np.any(plane(binding, output_plane)[~valid, :3])
    # Debug branches must not mutate renderer state.
    state = {key: data for key, data in captured.items()
             if key.startswith('final/') and key != 'final/buffer6'}
    return state


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT)
    OUT = parser.parse_args().output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'temp/allpass').mkdir(parents=True, exist_ok=True)
    ctx = moderngl.create_standalone_context(require=430)
    try:
        report = {'gpu': ctx.info['GL_RENDERER'],
                  'architecture': architecture(ctx), 'spatial': spatial(ctx),
                  'gate_spatial': gate_spatial(ctx),
                  'response': response(ctx), 'pipeline': []}
        for width, height in ((17, 19), (37, 23)):
            reference = pipeline(ctx, width, height, 0)
            for debug_view in (23, 25, 36, 38):
                current = pipeline(ctx, width, height, debug_view)
                assert current == reference, ('debug mutated state', debug_view)
            report['pipeline'].append({'size': [width, height],
                'direct_publication_chroma_sigma_invalid_history_and_debug_isolation': 'passed'})
        (OUT / 'validation.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(json.dumps(report, indent=2), flush=True)
    finally:
        ctx.release()


if __name__ == '__main__':
    main()
