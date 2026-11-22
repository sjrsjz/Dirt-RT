#version 430 core

#include "/lib/constants.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(16, 8, 3);

#ifdef ATMOSPHERE_LUT
#define ATMOSPHERE_LUT_BUILD
#include "/lib/atmosphere/integrate.glsl"
#endif

void main() {
#ifdef ATMOSPHERE_LUT
    if (atmosphereLuts.rebuildSky == 0u) return;
    ivec3 texel = ivec3(gl_GlobalInvocationID);
    float height = atmosphereSkyLayerHeight(texel.z);
    vec2 uv = vec2(texel.xy) / vec2(ATMOSPHERE_SKY_SIZE.xy - 1);
    float sunCosine = atmosphereLuts.bakedSunCosine;
    vec2 cosines = atmosphereDirectionCosines(height, uv, sunCosine);
    float lengthKm = uv.y < 0.5 ? atmosphereGroundDistance(height, cosines.x)
        : atmosphereTopDistance(height, cosines.x);
    AtmosphereRay ray = makeAtmosphereRay(height, cosines.x, sunCosine, cosines.y);
    AtmosphereAerial integral = integrateAtmosphereRay(ray, lengthKm, 32);
    atmosphereLuts.sky[atmosphereLayerIndex(texel, ATMOSPHERE_SKY_SIZE)]
        = packAtmosphereRgb(integral.radiance);
#endif
}
