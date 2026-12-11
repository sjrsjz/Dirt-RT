#ifndef DIRT_RT_LIB_COMMON_GLSL
#define DIRT_RT_LIB_COMMON_GLSL

// Compatibility facade. New modules should include their direct dependencies.

#include "/lib/constants.glsl"
#include "/lib/math/random.glsl"
#include "/lib/math/sampling.glsl"
#include "/lib/pbr/fresnel.glsl"
#include "/lib/pbr/ggx.glsl"

float ensurePositive(float x, float defaultValue) {
    return (x <= 0.0 || isnan(x) || isinf(x)) ? defaultValue : x;
}

#endif // DIRT_RT_LIB_COMMON_GLSL
