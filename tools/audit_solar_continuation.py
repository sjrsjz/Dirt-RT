"""GPU regressions for secondary sun ownership and off-screen water PSR.

Use production GLSL with controlled light, BRDF, visibility and cache queries.
The fixture checks routing and MIS, not the appearance of an in-game scene.
"""
import moderngl
import numpy as np

from audit_primary_di import LIB, RT, function


def fixture():
    path = (RT / 'path_trace.glsl').read_text(encoding='utf-8')
    coverage = path[path.index('int bounceNumber ='):path.index('if (hasL2 && selectedL2)')]
    psr = LIB / 'buffers/psr_buffer.glsl'
    return """#version 430 core
layout(local_size_x=64) in;
layout(std430,binding=0) writeonly buffer Output { vec4 results[]; };
#define BLOCK_WATER 1000
#define REFLECTION 1
#define RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD 0.35
#define RADIANCE_CACHE_DIFFUSE_MIN_BOUNCE 2
#define PI 3.14159265
#define SPECULAR_DELTA_ALPHA 1e-5
struct material { vec3 Cs, Cd; vec2 S, R; };
struct LobeProbs { float P_diff, P_spec; };
struct RadianceCache { float value; };
bool valid, blocked;
int shadows=0;
int cacheReads=0;
uniform int reflectionDepth, MaxRay;
uniform float primaryAlpha, RADIANCE_CACHE_FIRST_REFLECTION_THRESHOLD;
float getRandom() {return 0.5;}
bool loadSecondaryRadianceCache(vec3 p, vec3 n, out RadianceCache c) {
    cacheReads++; c.value=3.0; return valid;
}
bool sampleDirectSun(vec3 p,vec3 ng,vec3 ns,vec3 l,int m,vec2 u,out vec3 wi,out vec3 Li,out float pdf) {
    shadows++; wi=-l; Li=vec3(2); pdf=2; return !blocked;
}
bool evaluateSurfaceDiffuseBRDF(vec3 wo,vec3 wi,vec3 ns,vec3 ng,vec3 c,float r,out vec3 f,out float q) {
    f=vec3(1,0,0); q=4; return true;
}
bool evaluateSpecularBRDF(vec3 wo,vec3 wi,vec3 ns,vec3 c,float a,float b,float e,float r,out vec3 f,out float q) {
    f=vec3(0,1,0); q=8; return true;
}
""" + function(RT / 'bsdf.glsl', 'float balanceHeuristic(') + function(
        RT / 'bsdf.glsl', 'bool isDeltaSpecular(') + function(
        RT / 'lighting.glsl', 'vec3 continuationSun(') + function(
        psr, 'struct PSRResolveData') + """;
PSRResolveData endpoint;
PSRResolveData readPSRResolve(uvec2 xy) {return endpoint;}
void writePSRTransport(uvec2 xy,PSRResolveData p) {endpoint=p;}
mat4 rtViewProjection=mat4(1);
float rtCurrentConeWidth,rtCurrentConeSpread=0.01;
bool isDarkened=false;
vec3 Sun=vec3(PI);
vec3 radianceCacheDiffuseIncident(RadianceCache c,vec3 n,vec3 ng,float y) {return vec3(c.value);}
vec3 skyDiscTransmittance(float y,float w) {return vec3(1);}
bool traceSunVisibility(vec3 p,vec3 wi,int medium,out vec3 t) {
    shadows++; t=vec3(medium==BLOCK_WATER ? 0.5 : 1.0); return !blocked;
}
""" + function(RT / 'primary_di.glsl', 'void shadeOffscreenWaterEndpoint(') + function(
        RT / 'path_trace.glsl', 'int firstReflectionL2Depth(') + """
void main() {
    int i=int(gl_GlobalInvocationID.x);
    bool surfaceInside=(i&1)!=0, cachedDiffuse=(i&2)!=0, cachedSpecular=(i&64)!=0;
    valid=(i&4)!=0;
    bool sharp=(i&8)!=0;
    blocked=(i&16)!=0;
    bool terminal=(i&32)!=0;
    int depth=1,current_type=0,activeMediumBlockID=surfaceInside ? BLOCK_WATER : 0;
    bool sampledDiffuseLobe=true, sunActive=true, refreshDiffuseHistory=false, arrivedViaSpecular=false;
    float cascadedRoughness2=1;
    int firstL2Depth=1;
    if (reflectionDepth > 0) {
        firstL2Depth=firstReflectionL2Depth(primaryAlpha);
        depth=reflectionDepth;
        arrivedViaSpecular=true;
        cascadedRoughness2=primaryAlpha*primaryAlpha;
        sampledDiffuseLobe=(i&32)==0;
        current_type=sampledDiffuseLobe ? 0 : REFLECTION;
    }
    vec3 n=vec3(0,1,0),ro_o=vec3(0),geometryNormal=n;
    material surf=material(vec3(1),vec3(1),vec2(0),vec2(sharp ? 0.04 : 0.8));
    LobeProbs lobes=LobeProbs(0.75,0.25);
""" + coverage + """
    if (reflectionDepth > 0) {
        results[2*i]=vec4(cacheReads, float(hasL2 && selectedL2), float(sunDiffuse), float(sunSpecular));
        return;
    }
    vec3 L=vec3(0);
    if (sunDiffuse || sunSpecular)
        L=continuationSun(ro_o,n,n,n,-n,activeMediumBlockID,surf,1.0,lobes,sunDiffuse,sunSpecular,!terminal);
    results[2*i]=vec4(L.xy,shadows,float(hasL2 && selectedL2));
    shadows=0;
    endpoint.endpointValid=true; endpoint.environment=false; endpoint.endpointShaded=false;
    endpoint.endpointRelative=vec3(cachedDiffuse ? 0.5 : 1.5,0,0);
    endpoint.geometryNormal=n; endpoint.macroNormal=n; endpoint.endpointMedium=activeMediumBlockID;
    endpoint.diffuseAlbedo=vec3(1); endpoint.surfaceLight=vec3(0.125);
    shadeOffscreenWaterEndpoint(uvec2(0),ro_o,-n);
    results[2*i+1]=vec4(endpoint.surfaceLight.r,shadows,float(endpoint.endpointShaded),0);
}
"""


def main():
    ctx = moderngl.create_standalone_context(require=430)
    shader = ctx.compute_shader(fixture())
    buf = ctx.buffer(reserve=128 * 32)
    buf.bind_to_storage_buffer(0)
    shader.run(2)
    ctx.memory_barrier()
    data = np.frombuffer(buf.read(), dtype='f4').reshape(128, 2, 4)
    for i, (lighting, psr) in enumerate(data):
        water, l1, valid, sharp, blocked, terminal = (bool(i & (1 << bit)) for bit in range(6))
        l2 = valid and not water
        d, s = not (l1 or l2), (sharp or not l2) and not (i & 64)
        # Li/pdf=1. Competitor densities are 0.75*4 and 0.25*8.
        expected = [d * (not blocked) * (1 if terminal else 0.4),
                    s * (not blocked) * (1 if terminal else 0.5), d or s, l2 and not l1]
        np.testing.assert_allclose(lighting, expected, atol=1e-6, err_msg=str(i))
        offscreen = not l1
        direct = (not blocked) * (0.5 if water else 1)
        np.testing.assert_allclose(psr, [0.125 + offscreen * (3 if l2 else direct),
                                         offscreen and not l2, offscreen, 0], atol=1e-6, err_msg=str(i))
    print('PASS 128 secondary sun cases and 64 water PSR cases')

    # Both lobes at a rough receiver behind a primary reflector. Indices 4
    # and 36 select diffuse and glossy respectively with a valid L2 entry.
    cases = [(0.0, 0.0, 5, 1, True), (0.0, 0.25, 5, 1, False),
             (0.249, 0.25, 5, 1, False), (0.25, 0.25, 5, 1, True),
             (0.5, 0.25, 5, 1, True), (0.0, 0.25, 5, 2, True),
             (0.0, 0.25, 2, 1, True)]
    for alpha, threshold, budget, depth, allowed in cases:
        shader['primaryAlpha'].value = alpha
        shader['RADIANCE_CACHE_FIRST_REFLECTION_THRESHOLD'].value = threshold
        shader['MaxRay'].value = budget
        shader['reflectionDepth'].value = depth
        shader.run(2)
        ctx.memory_barrier()
        routing = np.frombuffer(buf.read(), dtype='f4').reshape(128,2,4)[:,0]
        for i in (4,36):
            np.testing.assert_array_equal(routing[i], [allowed, allowed, not allowed, not allowed])
        if not allowed:
            assert not routing[:,0].any()
            np.testing.assert_array_equal(routing[6], [0,0,0,1])  # L1 diffuse
            np.testing.assert_array_equal(routing[68], [0,0,1,0])  # L1 specular
    print('PASS first reflection L2 threshold, L1 coverage, solar fallback and bounce budget')


if __name__ == '__main__':
    main()
