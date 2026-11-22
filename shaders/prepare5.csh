#version 430 core

#include "/lib/constants.glsl"

layout(local_size_x = 8, local_size_y = 8) in;
const ivec3 workGroups = ivec3(6, 4, 1);

#ifdef ATMOSPHERE_LUT
#define ATMOSPHERE_LUT_BUILD
#include "/lib/atmosphere/integrate.glsl"
#endif

void main() {
#ifdef ATMOSPHERE_LUT
    if (atmosphereLuts.rebuildAerial == 0u) return;
    ivec2 texel = ivec2(gl_GlobalInvocationID.xy);
    vec2 uv = vec2(texel) / vec2(ATMOSPHERE_AERIAL_SIZE.xy - 1);
    float height = atmosphereLuts.skyHeight;
    float sunCosine = atmosphereLuts.bakedSunCosine;
    vec2 cosines = atmosphereDirectionCosines(height, uv, sunCosine);
    AtmosphereRay ray = makeAtmosphereRay(height, cosines.x, sunCosine, cosines.y);

    // A single invocation integrates all distances for one direction.
    // Quadratic spacing gives more resolution to short Minecraft sight lines.
    AtmosphereAerial integral = AtmosphereAerial(vec3(0.0), vec3(0.0));
    float startKm = 0.0;
    for (int z = 0; z < ATMOSPHERE_AERIAL_SIZE.z; ++z) {
        float fraction = float(z) / float(ATMOSPHERE_AERIAL_SIZE.z - 1);
        float endKm = atmosphereLuts.aerialDistance * fraction * fraction;
        if (z > 0) integrateAtmosphereStep(ray, startKm, endKm, integral);
        int index = atmosphereLayerIndex(ivec3(texel, z), ATMOSPHERE_AERIAL_SIZE);
        atmosphereLuts.aerial[index] = uvec4(packAtmosphereRgb(integral.radiance),
            packAtmosphereRgb(integral.opticalDepth));
        startKm = endKm;
    }
    if (all(equal(texel, ivec2(0)))) atmosphereLuts.ready = ATMOSPHERE_READY;
#endif
}
