"""GPU regression of the actual L2 layout, temporal pass and RGB projection."""
import re

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, frame_state, gl_source
from audit_primary_di import RT, function


FIXTURE = '''#version 430 core
#define main filterCache
#include "/post/temporal_radiance_cache.glsl"
#undef main
#undef ATMOSPHERE_LUT
#undef END_SKYBOX
#define END_SKYBOX 0
vec3 Sun = vec3(PI);
vec3 skySunDirection() { return vec3(0,1,0); }
vec3 skyDiscTransmittance(float y, float cosTheta) { return vec3(1,0.75,0.5); }
#include "/lib/lighting/radiance_cache_sun.glsl"
layout(std430,binding=8) readonly buffer Queries {vec4 samples[];};
layout(std430,binding=9) writeonly buffer Results {vec4 results[];};
uniform int stage;
void main() {
    if (stage==1) { filterCache(); return; }
    uint index=gl_GlobalInvocationID.x+64u*gl_GlobalInvocationID.y+4096u*gl_GlobalInvocationID.z;
    uint slot=index>>6u, k=index&63u;
    RadianceCacheAddress a=RadianceCacheAddress(slot,slot,k);
    uint offset=(index%8192u)*5u;
    if (stage==0 || stage==3) {
        if (index==0u) rcStore(RC_HEADER_MAGIC_ADDR, RC_MAGIC);
        if (k==0u) {
            rcStore(rcMetaAddress(slot,RC_META_TOKEN),slot);
            rcStore(rcMetaAddress(slot,RC_META_PIN_FRAME),rcFrameTag(uint(frame_id)));
            rcStore(rcMetaAddress(slot,RC_META_BIRTH_FRAME),rcFrameTag(uint(frame_id)-uint(stage!=0)));
            rcStore(rcMetaAddress(slot,RC_META_KEY_X),slot&15u);
            rcStore(rcMetaAddress(slot,RC_META_KEY_Y),(slot>>4u)&15u);
            rcStore(rcMetaAddress(slot,RC_META_KEY_Z),slot>>8u);
        }
        RadianceCache c=emptyCache();
        c.nEff=1.0; c.updateCount=uint(1+stage/3);
        if (stage==0) {
            accumulateRcIncident(c.moments,samples[offset].xyz,samples[offset+1u].xyz);
            accumulateRcIncident(c.moments,samples[offset+2u].xyz,samples[offset+3u].xyz);
            c.sunTransmittance=vec3(1,128.0/255.0,0);
        }
        storeRadianceCachePlanesResolved(a,RC_CURRENT,c);
        return;
    }
    if (stage==4) {
        RadianceCache c=emptyCache();
        c.sunTransmittance=vec3(1,0,1);
        c.nEff=16.0;
        RadianceCache dark=emptyCache();
        dark.nEff=1.0;
        dark.sunTransmittance=vec3(0,1,0);
        for(int j=0;j<96;j++) {
            c=smoothTemporalRadiance(dark,c);
            c.sunTransmittance=quantizeRcSun(c.sunTransmittance,ivec3(index),c.updateCount);
        }
        results[index]=vec4(c.sunTransmittance,float(RC_TOTAL_WORDS));
        return;
    }
    RadianceCache c=loadRadianceCachePlanesResolved(a,RC_FILTERED);
    vec3 n=samples[offset+4u].xyz;
    vec3 indirect=rcIndirectIncident(c.moments,n);
    vec3 full=radianceCacheDiffuseIncident(c,n,n,0);
    results[2u*index]=vec4(indirect,c.nEff);
    results[2u*index+1u]=vec4(full-indirect,float(c.updateCount));
}
'''


def cpu_reference(samples):
    # Independent, double precision construction from dyadic products.
    rgb = samples[:, [0, 2], :3].astype('f8')
    w = samples[:, [1, 3], :3].astype('f8')
    n = samples[:, 4, :3].astype('f8')
    energy = rgb.sum(axis=1)
    v = np.einsum('bkr,bki->bri', rgb, w)
    D = np.einsum('bkr,bki,bkj->brij', rgb, w, w) - energy[:, :, None, None]*np.eye(3)/3
    # The GPU stores only the five independent entries.
    energy, v, D = (x.astype('f2').astype('f8') for x in (energy, v, D))
    D[:, :, 2, 2] = -D[:, :, 0, 0] - D[:, :, 1, 1]
    c = np.clip(np.einsum('bri,bi->br', v, n), -energy, energy)
    dn = np.einsum('brij,bj->bri', D, n)
    h = np.einsum('bri,bi->br', dn, n)
    q = np.clip(h+energy/3, 0, energy)
    tr = np.sum(D*D, axis=(2, 3))
    s = energy/4 + 15*h/32 + (-25*h*h/64 - 5*tr/224
        + 25*np.sum(dn*dn, axis=2)/112)/np.maximum(energy, 1e-15)
    lo = np.maximum(np.abs(c), q)
    return 2*(c + np.clip(2*s, lo, np.maximum(lo, np.sqrt(energy*q))))


def audit_solar_response(ctx, folder):
    # Use the real BSDF and L2 functions. Fix the atmosphere, the environment
    # factor and the shadow result so each contribution has a known value.
    lighting = RT / 'lighting.glsl'
    bsdf = (RT / 'bsdf.glsl').read_text(encoding='utf-8')
    source = FIXTURE.split('layout(std430,binding=8)')[0] + '''
#include "/lib/pbr/ggx.glsl"
#include "/lib/pbr/fresnel.glsl"
#include "/lib/rt/raytrace/types.glsl"
struct material {vec3 Cs;vec2 S;vec4 R;};
float S_R=0.00465;
bool isDarkened=false;
bool blocked=false;
uint shadowCount=0u;
bool traceSunVisibility(vec3 origin, vec3 wi, int medium, out vec3 value) {
    shadowCount++;
    value=vec3(1,0.5,0.25);
    return !blocked && all(equal(wi,skySunDirection()));
}
vec3 GetSpecularDominantDirection(vec3 n,vec3 v,float a) {return n;}
float transportIorFromMaterial(material s) {return 1.0;}
vec3 evaluateSpecularAlbedo(material s,vec3 v,vec3 n,float eta) {return vec3(0.25);}
''' + bsdf[bsdf.index('HalfVector computeHalfVector'):bsdf.index("// Burley's")] + \
        function(RT.parent/'radiance_cache_rgen.glsl', 'vec3 sampleProbeSun(') + \
        function(lighting, 'vec3 evaluateCachedDiffuseLighting(') + \
        function(lighting, 'vec3 evaluateCachedRoughSpecularLighting(') + '''
layout(std430,binding=9) writeonly buffer Results {vec4 results[];};
void main() {
    uint i=gl_LocalInvocationIndex;
    vec3 n=skySunDirection();
    vec3 ng=(i&1u)==0u ? n : -n;
    blocked=(i&2u)!=0u;
    isDarkened=(i&4u)!=0u;
    RadianceCache c=emptyCache();
    c.sunTransmittance=sampleProbeSun(vec3(0));
    c.moments.energy=vec3(1.0);
    LobeProbs lobes=LobeProbs(0.5,0.0,0.5,vec3(1.5));
    material surf=material(vec3(.8),vec2(1,0),vec4(.5,0,0,0));
    vec3 d=evaluateCachedDiffuseLighting(c,n,ng,0,lobes);
    vec3 r=evaluateCachedRoughSpecularLighting(c,-n,n,ng,0,surf,lobes);
    results[2u*i]=vec4(d,shadowCount);
    results[2u*i+1u]=vec4(r,0);
}
'''
    path = folder/'solar.csh'
    path.write_text(source, encoding='utf-8')
    shader = ctx.compute_shader(gl_source(ROOT/'shaders', path))
    result = ctx.buffer(reserve=64*32)
    result.bind_to_storage_buffer(9)
    shader.run(1)
    ctx.memory_barrier()
    data = np.frombuffer(result.read(), 'f4').reshape(64, 2, 4)
    for i, (diffuse, reflection) in enumerate(data[:8]):
        direct = np.array([1, .375, .125]) if i == 0 else np.zeros(3)
        assert diffuse[3] == int(i < 4)
        np.testing.assert_allclose(diffuse[:3], (1+direct)*1.5, atol=1e-5)
        # At normal incidence and alpha=.5, GGX f*NoL = F0/pi.
        np.testing.assert_allclose(reflection[:3], (.25+.8*direct)/.5, atol=1e-5)
    print('PASS solar visibility, diffuse and GGX with and without direct sunlight')


def main():
    folder = ROOT / 'temp/rc9_audit'
    folder.mkdir(parents=True, exist_ok=True)
    fixture = folder / 'pool.csh'
    fixture.write_text(FIXTURE, encoding='utf-8')
    ctx = moderngl.create_standalone_context(require=430)
    shader = ctx.compute_shader(gl_source(ROOT/'shaders', fixture, {'RADIANCE_CACHE_UPDATE_PERIOD': 4,
                                                                  'RADIANCE_CACHE_FILTER_MAX_HIST': 16.0}))
    properties = (ROOT/'shaders/shaders.properties').read_text(encoding='utf-8')
    size = int(re.search(r'^bufferObject\.5\s*=\s*(\d+)', properties, re.M)[1])
    frame = ctx.buffer(frame_state(64, 64))
    frame.bind_to_storage_buffer(1)
    pool = ctx.buffer(reserve=size)
    pool.clear()
    pool.bind_to_storage_buffer(5)
    rng = np.random.default_rng(752)
    samples = rng.random((8192, 5, 4), dtype='f4')
    for j in (1, 3, 4):
        t = samples[:, j, :3]
        t[:] = t*2-1
        t /= np.linalg.norm(t, axis=1)[:, None]
    samples[:3, [0, 2], :3] = 0
    samples[:3, 4, :3] = [[0,1,0], [1,0,0], [0,-1,0]]
    queries = ctx.buffer(samples.tobytes())
    queries.bind_to_storage_buffer(8)
    output = ctx.buffer(reserve=4096*64*32)
    output.bind_to_storage_buffer(9)

    def run(stage):
        shader['stage'].value = stage
        shader.run(16, 16, 16 if stage != 4 else 1)
        ctx.memory_barrier()

    run(0)
    run(1)
    run(2)
    initial = np.frombuffer(output.read(), 'f4').reshape(-1, 2, 4)
    assert np.isfinite(initial).all() and np.all(initial[:, :, 3] == 1)
    assert np.all(initial[:, 0, :3] >= 0)
    np.testing.assert_array_equal(initial, np.tile(initial[:8192], (32, 1, 1)))
    ref = cpu_reference(samples)
    errors = np.abs(ref-initial[:8192, 0, :3])
    # FP32 contraction can change FP16 tie rounding in the encoding.
    assert np.quantile(errors, .999) < .002 and errors.max() < .012, errors.max()
    solar = np.maximum(0, samples[:, 4, 1:2]) * [1, .75*128/255, 0]
    np.testing.assert_allclose(initial[:8192, 1, :3], solar, atol=2e-6)
    run(3)
    run(1)
    run(2)
    second = np.frombuffer(output.read(), 'f4').reshape(-1, 2, 4)
    changed = second[:, 0, 3] == 2
    assert .22 < changed.mean() < .28
    assert np.all(changed.reshape(-1, 64) == changed[::64, None])
    np.testing.assert_array_equal(second[~changed], initial[~changed])
    assert np.all(second[changed, 1, 3] == 2)
    np.testing.assert_allclose(second[changed, 0, :3], .5*initial[changed, 0, :3], atol=2e-5)
    np.testing.assert_allclose(second[changed, 1, :3], .5*initial[changed, 1, :3], atol=.002)
    run(4)
    result = np.frombuffer(output.read(size=4096*16), 'f4').reshape(-1, 4)
    assert np.all(result[:, 3] * 4 == size)
    assert np.all(result[:, :3] == [0,1,0])
    print(f'PASS {size:,} bytes, {len(initial):,} voxels, {changed.sum():,} updated, '
          f'9DOF max absolute error {errors.max():.6g}, no residual solar codes')
    audit_solar_response(ctx, folder)


if __name__ == '__main__':
    main()
