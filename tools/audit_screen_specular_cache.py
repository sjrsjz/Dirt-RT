"""Run the GGX L1 history read against synthetic filtered reflection buffers."""
import math

import moderngl
import numpy as np

from audit_post_pipeline import ROOT, frame_state, gl_source, write_frame_camera
from audit_primary_di import RT, function


def fixture():
    return '''#version 430 core
layout(local_size_x=1) in;
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/pbr/ggx.glsl"
#include "/lib/pbr/fresnel.glsl"
#include "/lib/rt/raytrace/types.glsl"
''' + ''.join(function(RT / 'bsdf.glsl', name) for name in (
        'bool isDeltaSpecular(', 'HalfVector computeHalfVector(', 'float evaluateSpecularVndfPdf('
    )) + '''
#include "/denoiser/history/screen_specular_cache.glsl"
layout(std430, binding=9) writeonly buffer Results {vec4 result[];};
uniform bool prepareHistory;
void main() {
    uint i=gl_GlobalInvocationID.x;
    uvec2 p=uvec2(8,8);
    vec3 n=vec3(0,0,1);
    vec3 point=vec3(0,0,-2);
    if (prepareHistory) {
        // q_old * Li, with wi at normal incidence. History roughness is perceptual.
        uvec4 words=momentPack(MomentState(vec4(0,0,1,1),vec2(0),1.0,0.25));
        writeMomentSpecularTemporalHistory(p, words, point, n,
            specularHistoryMaterialSignature(7u), 4.0, sqrt(0.5));
        reflectBuffer.data[addr(SPEC_N_HISTMETA,p)]=words;
        return;
    }
    float alpha=i==1u ? 0.49 : i==2u ? 0.8 : i==3u ? 0.0188 : 0.5;
    if (i==4u) point.z=-3.0;
    if (i==5u) point.x=4.0;
    if (i==6u) point.z=2.0;
    vec3 wo=i==7u ? normalize(vec3(1,0,0.2)) :
        i==8u ? normalize(vec3(0.5,0,0.8660254)) : n;
    if (i==9u) point.x=0.04;
    if (i==10u) point.x=0.25;
    vec3 light=vec3(0);
    bool hit=screenSpecularEligible(alpha) && readScreenSpecularCache(point,
        i==11u ? -n : n, i==12u ? vec3(1,0,0) : n, wo, i==13u ? 8u : 7u,
        alpha,vec3(0.8,0.5,0.2),i==14u ? 5u : 4u,light);
    result[i]=vec4(light,float(hit));
}
'''


def hemisphere(alpha, no_v):
    """Integrate the reflection PDF and f*cos over the upper hemisphere."""
    z = (np.arange(128) + .5) / 128
    x = np.cos(np.arange(192)[:, None] * (2 * math.pi / 192)) * np.sqrt(1 - z*z)
    v = no_v
    t = 1 + v*z + math.sqrt(1 - v*v)*x
    a2 = alpha*alpha
    root_v = math.sqrt(a2 + (1 - a2)*v*v)
    # Includes the solid angle of a hemisphere for uniform quadrature.
    q = a2 / ((1 - (1 - a2)*(v+z)**2/(2*t))**2 * (v + root_v))
    visibility = z*(v + root_v)/(z*root_v + v*np.sqrt(a2 + (1 - a2)*z*z))
    energy = q * visibility
    return [q.mean(), (q*z).mean(), energy.mean(), (energy*(1-np.sqrt(.5*t))**5).mean()]


def audit_environment(ctx, source):
    grid = [(a, v) for a in np.linspace(.3, 1, 15) for v in np.linspace(.1, 1, 19)]
    reference = np.array([hemisphere(*p) for p in grid])
    normal = np.array([hemisphere(a, 1)[:2] for a, _ in grid])
    source.write_text(fixture().split('uniform bool prepareHistory;')[0] + '''
layout(std430,binding=8) readonly buffer Input {vec4 cases[];};
void main() {
    uint i=gl_GlobalInvocationID.x;
    vec4 c=cases[i];
    float a=c.x,v=c.y;
    vec3 n=vec3(0,0,1), wo=vec3(sqrt(1-v*v),0,v);
    SpecularMaxEnt signal=SpecularMaxEnt(vec4(0,0,c.w,c.z),vec2(0));
    vec3 light;
    bool hit=resolveScreenSpecular(signal,n,wo,n,n,a,a,vec3(1),light);
    vec3 response=screenGgxEnvironment(v,a,vec3(1,0,0));
    result[i]=vec4(screenVndfMass(v,a),response.rg,hit ? light.r : -1.0);
}
''', encoding='utf-8')
    shader = ctx.compute_shader(gl_source(ROOT / 'shaders', source))
    cases = ctx.buffer(np.column_stack([grid, normal]).astype('f4').tobytes())
    cases.bind_to_storage_buffer(8)
    results = ctx.buffer(reserve=len(grid)*16)
    results.bind_to_storage_buffer(9)
    shader.run(len(grid))
    ctx.memory_barrier()
    data = np.frombuffer(results.read(), dtype='f4').reshape(-1, 4)
    np.testing.assert_allclose(data[:, 0], reference[:, 0], atol=2e-4)
    np.testing.assert_allclose(data[:, 1], reference[:, 2], atol=.012)
    np.testing.assert_allclose(data[:, 2], reference[:, 3], atol=.006)
    accepted = np.array([v >= 1 - 2*a*a + 1e-5 for a, v in grid])
    assert np.all(data[accepted, 3] >= 0)
    relative = np.abs(data[accepted, 3]/reference[accepted, 2] - 1)
    assert relative.max() < .036
    print(f'PASS {len(grid)} hemisphere integrals, {accepted.sum()} accepted view changes, '
          f'max unit-Fresnel relative error {relative.max():.2%}')


def main():
    ctx = moderngl.create_standalone_context(require=430)
    folder = ROOT / 'temp/screen_specular_cache_audit'
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / 'fixture.csh'
    source.write_text(fixture(), encoding='utf-8')
    state = frame_state(17, 17)
    write_frame_camera(state, np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                                        [0, 0, -1.01, -.2], [0, 0, -1, 0]], dtype='f4'))
    frame = ctx.buffer(state)
    frame.bind_to_storage_buffer(1)
    history = ctx.buffer(reserve=24 * 24 * 16 * 5)
    history.clear()
    history.bind_to_storage_buffer(3)
    result = ctx.buffer(reserve=15 * 16)
    result.bind_to_storage_buffer(9)
    for threshold in (0.0, 0.35, 0.50, 0.55):
        shader = ctx.compute_shader(gl_source(ROOT / 'shaders', source, {
            'RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD': threshold}))
        if 'prepareHistory' in shader:
            shader['prepareHistory'].value = True
            shader.run(1)
            ctx.memory_barrier()
            shader['prepareHistory'].value = False
        shader.run(15)
        ctx.memory_barrier()
        data = np.frombuffer(result.read(), dtype='f4').reshape(-1, 4)
        expected = np.zeros(15)
        if 0 < threshold <= 0.50:
            expected[[0, 8, 9]] = 1
            expected[1] = float(threshold <= 0.49)
            # Single direction reference: f_new * cos / q_old, GGX alpha=0.5.
            f0 = np.array([.8, .5, .2])
            np.testing.assert_allclose(data[[0, 9], :3], [f0, f0], atol=.002)
            v = math.cos(math.pi / 6)
            h2 = (1 + v) / 2
            ratio = (.25 / (1 - .75 * h2))**2 * 2 / (v + math.sqrt(.75 * v*v + .25))
            ref = ratio * (f0 + (1 - f0) * (1 - math.sqrt(h2))**5)
            np.testing.assert_allclose(data[8, :3], ref, atol=.002)
        np.testing.assert_array_equal(data[:, 3], expected)
        assert np.isfinite(data).all()
        shader.release()
        print(f'PASS 15 reflection history cases at minimum alpha {threshold}')
    audit_environment(ctx, folder / 'environment.csh')


if __name__ == '__main__':
    main()
