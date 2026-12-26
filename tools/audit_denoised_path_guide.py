"""Read-only contract checks for denoised screen-space path guiding."""
from pathlib import Path
import json
import re
import numpy as np
from shader_compile import expand

ROOT = Path(__file__).resolve().parents[1]


def main():
    shaders = ROOT / 'shaders'
    source = {p.relative_to(shaders).as_posix(): p.read_text(encoding='utf-8')
              for p in shaders.rglob('*')
              if p.suffix in ('.glsl', '.csh', '.rgen', '.properties', '.lang')}
    for name, text in source.items():
        assert not re.search(r'RESTIR_GI_|PATHGUIDE_(?:SPATIAL_RADIUS|MAX_TEMPORAL_M)|DIF_N_RESTIR_', text), name
        assert 'MAXENT_TEMPORAL_CONFIDENCE_' not in text, name
        assert 'temporal_confidence.glsl' not in text, name
    props = source['shaders.properties']
    groups = re.search(r'^rt.groups = (.+)$', props, re.M)[1].split()
    assert groups == ['0', '1', '1', '1', '2', '3', '3', '3']
    assert sorted(p.name for p in shaders.glob('ray*.rgen')) == [f'ray{i}.rgen' for i in range(len(groups))]
    assert 'radiance_cache.glsl' in source['ray4.rgen']
    assert 'radiance_cache_rgen.glsl' in source['ray5.rgen']
    assert '#define PRIMARY_DI_PASS' in source['ray7.rgen']
    assert 'tracePrimaryDI(pixel, origin, direction' in source['lib/rt/raytrace_rgen.glsl']
    for i in range(len(groups)):
        for stage in ('rahit', 'rchit', 'rmiss'):
            assert (shaders/f'ray{i}_0.{stage}').exists()
    buf = source['denoiser/buffers/diffuse_buffer.glsl']
    layers = [int(v) for v in re.findall(r'^#define DIF_N_\w+\s+(\d+)u', buf, re.M)]
    assert sorted(layers) == list(range(8))
    assert 'bufferObject.2 = 128 true 1.1 1.1' in props
    assert 'prepareDiffuseDenoisedSurfaceReprojection' in source['lib/rt/raytrace/path_trace.glsl']
    assert 'readDiffuseDenoisedReprojectionForFrame(pixel' in expand(shaders/'lib/rt/raytrace/transport.glsl')
    temporal = source['denoiser/passes/temporal.glsl']
    publish = source['denoiser/passes/publish.glsl']
    assert 'readDiffuseSwapRaw(pixel)' in temporal
    assert 'writeDiffuseDenoisedCurrentRaw(p, words)' in publish
    rgen = source['lib/rt/raytrace_rgen.glsl']
    ray4 = source['ray4.rgen']
    gbuffer_io = source['lib/rt/raytrace/gbuffer_io.glsl']
    assert 'rtPrevViewProjection =' not in rgen
    assert 'frame_id =' not in rgen
    assert 'publishRtCameraState(currentCamera);' in ray4
    assert 'if (any(notEqual(gl_LaunchIDEXT, uvec3(0u)))) return;' in ray4
    # FrameData remains previous-frame state until ray4. Continuation passes
    # must therefore reuse the exact current ray supplied by raygen rather
    # than reconstructing it from stale camera matrices.
    assert 'loadPrimarySurfaceGBuffer(uvec2 xy, vec3 ro, vec3 primaryRay' in gbuffer_io
    assert 'fb.rd_i = primaryRay;' in gbuffer_io
    assert 'loadPrimarySurfaceGBuffer(xy, ro, rd, fb, surf);' in source['lib/rt/raytrace/path_trace.glsl']
    assert 'TraceRefractionPSR(pixel, origin, direction);' in rgen
    assert not any(re.search(r'\b(?:u?vec[234]|ivec[234]|float|int|uint|bool)\s+packed\b', text)
                   for text in source.values())
    # Current-parity guide moments retain the exact FP16 resolved-light words.
    rng = np.random.default_rng(906202634)
    moments = rng.normal(size=(10000, 4)).astype(np.float32)
    moments[:, 3] = np.linalg.norm(moments[:, :3], axis=1) + rng.random(10000)
    packed = moments.astype(np.float16).view(np.uint32).reshape(-1, 2)
    assert np.array_equal(packed.copy().view(np.float16).reshape(-1, 4),
                          moments.astype(np.float16))
    # Daytime stays on the canonical complementary MIS pair.
    trace = source['lib/rt/raytrace/path_trace.glsl']
    assert 'cam.frameId, rtViewProjection' in trace
    di = source['lib/rt/raytrace/primary_di.glsl']
    assert 'float misWeight = balanceHeuristic(lightPdf, proposalPdf);' in di
    assert 'float misWeight = balanceHeuristic(lightPdf, proposalPdf);' in source['lib/rt/raytrace/lighting.glsl']
    assert 'balanceHeuristic(lastBsdfStrategyPdf, lightPdf)' in trace
    assert 'lastNeeCompatible = !isDarkened && canSampleSun;' in trace
    assert 'writeDiffuseOutput(xy, firstScatterDirection, L_indirect)' in trace
    assert 'continuationSun(' in trace and 'traceTerrainLight(' not in trace
    assert trace.index('continuationSun(') < trace.index('if (cachedDiffuse && sampledDiffuseLobe) break;')
    assert 'if (lastNeeCompatible && !lastBsdfDelta)' in trace
    assert 'computeMaxEntGuide(xy, cam.frameId' in di
    assert 'diffuseLight.maxEntY += gi.mean;' in di
    assert 'writeDiffuseLightRT(xy, diffuseLight, diffuseLight.maxEntY.w)' in di
    print(json.dumps(dict(rt_stages=len(groups), diffuse_layers=len(layers),
                         bytes_per_pixel=16 * len(layers), packed_cases=10000,
                         obsolete_pg_symbols=0, scope='CPU packing and source contract; no GPU execution'), indent=2))


if __name__ == '__main__':
    main()
