"""GPU check of the primary reservoir and probe balance weights with fixed light proposals."""
from pathlib import Path

import moderngl
import numpy as np


LIB = Path(__file__).resolve().parents[1] / 'shaders/lib'
RT = LIB / 'rt/raytrace'
COUNT = 65536


def function(path, marker):
    source = path.read_text(encoding='utf-8')
    start = source.index(marker)
    return source[start:source.index('\n}', start) + 2] + '\n'


def shader_source(m):
    primary = (RT / 'primary_di.glsl').read_text(encoding='utf-8')
    return '#version 430 core\n#define TERRAIN_DI_RIS_CANDIDATES %d\n' % m + """
#define PI 3.141592653589793
#define EON_ENABLED 1
#define TERRAIN_LIGHT_BVH
#define TERRAIN_DI_RIS_STRENGTH 1.0
layout(local_size_x=64) in;
layout(std430,binding=0) readonly buffer Input { float u[]; };
layout(std430,binding=1) writeonly buffer Output { vec4 values[]; };
uniform float share;
uniform float guiding;
struct GuideInfo { vec3 axis; float kappa, prob, lowerMass; };
struct VltLightSample { vec3 position; float pdf; };
struct MaxEntEncoding { vec4 maxEntY; vec2 CoCg; };
#define SpecularMaxEnt MaxEntEncoding
uint draws=0u, randomIndex=0u, shadows=0u;
float getRandom() { return u[gl_GlobalInvocationID.x*TERRAIN_DI_RIS_CANDIDATES+randomIndex++]; }
float maxent_guiding_pdf(vec3 wi, vec3 axis, float kappa) {
    return (1.0 + dot(wi,axis))/(4.0*PI);
}
float evaluateSpecularVndfPdf(vec3 wo, vec3 wi, vec3 ns, float alpha, float v) {
    return max(0.0, 0.25 + wi.x);
}
bool sampleTerrainLightCandidate(vec3 origin, vec3 ng, vec3 ns, out VltLightSample light,
        out vec3 wi, out float d) {
    uint i=draws++;
    float x=(float(i^1u)-2.0)*0.15;
    wi=vec3(x,0,sqrt(1.0-x*x));
    d=1.0;
    light=VltLightSample(origin+wi,0.5);
    return i!=2u;
}
bool traceTerrainLight(vec3 origin, VltLightSample light, vec3 wi, float d, bool water, out vec3 Li) {
    shadows++;
    Li=vec3(1);
    return wi.x<0.65;
}
""" + function(LIB / 'lighting/maxent_encode.glsl', 'MaxEntEncoding radiance_to_maxent(') + \
        function(LIB.parent / 'denoiser/buffers/specular_buffer.glsl',
                 'SpecularMaxEnt specularMaxEntFromRgbDirection(') + \
        function(RT / 'bsdf.glsl', 'float balanceHeuristic(') + \
        function(RT / 'guiding.glsl', 'float primaryGuideMixturePdf(') + \
        function(RT / 'lighting.glsl', 'vec3 primaryDiffuseLightSample(') + \
        function(LIB / 'rt/radiance_cache_rgen.glsl', 'const float RC_SPHERE_PDF') + \
        primary[primary.index('struct DirectSurface'):primary.index('void tracePrimaryDI(')] + """
void main() {
    uint i=gl_GlobalInvocationID.x;
    vec3 n=vec3(0,0,1);
    DirectSurface s=DirectSurface(vec3(0),n,n,n,0.5,1.0,share<1.0,share>0.0,share);
    GuideInfo dg=GuideInfo(vec3(1,0,0),0,guiding,0.5);
    GuideInfo sg=GuideInfo(-dg.axis,0,guiding,0.5);
    MaxEntEncoding a=MaxEntEncoding(vec4(0),vec2(0)), b=a;
    sampleJointTerrain(s,dg,sg,false,a,b);
    float ratio=exp2(float(i%32u)-16.0);
    float weight=probeLightWeight(ratio*RC_SPHERE_PDF);
    values[i]=vec4(a.maxEntY.w,b.maxEntY.w,shadows,weight+ratio*weight);
}
"""


def main():
    ctx = moderngl.create_standalone_context(require=430)
    rng = np.random.default_rng(791)
    inputs = ctx.buffer(rng.random(COUNT * 8, dtype='f4').tobytes())
    inputs.bind_to_storage_buffer(0)
    result = ctx.buffer(reserve=COUNT * 16)
    result.bind_to_storage_buffer(1)
    for m in (1, 2, 4, 8):
        shader = ctx.compute_shader(shader_source(m))
        x = ((np.arange(m) ^ 1) - 2) * 0.15
        q = np.maximum(0, 0.25 + x)
        visible = (np.arange(m) != 2) & (x < 0.65)
        for share in (0.0, 0.05, 0.5, 0.95, 1.0):
            for g in (0.0, 0.75):
                shader['share'].value = share
                shader['guiding'].value = g
                shader.run(COUNT // 64)
                ctx.memory_barrier()
                data = np.frombuffer(result.read(), dtype='f4').reshape(-1, 4)
                assert np.isfinite(data).all()
                assert np.all(data[:, 2] == 1)
                np.testing.assert_allclose(data[:, 3], 1.0, atol=2e-7)
                # Reference averages every candidate, including rejected and shadowed draws.
                dp = (1 - g/2) / (2*np.pi) + g*(1+x) / (4*np.pi)
                sp = (1 - g/2) * q + g*(1-x) / (4*np.pi)
                expected = [np.mean(visible / (0.5+dp)) * (share < 1),
                            np.mean(visible * q / (0.5+sp)) * (share > 0)]
                samples = data[:, :2].astype('f8')
                error = np.abs(samples.mean(axis=0) - expected)
                limit = 6 * samples.std(axis=0) / np.sqrt(COUNT) + 1e-6
                assert np.all(error < limit), (m, share, g, error, limit)
        shader.release()
        print(f'PASS  M={m}  joint RIS, visibility count and probe MIS')


if __name__ == '__main__':
    main()
