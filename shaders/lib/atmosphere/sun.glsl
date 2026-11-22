#ifndef DIRT_RT_ATMOSPHERE_SUN_GLSL
#define DIRT_RT_ATMOSPHERE_SUN_GLSL

#include "/lib/settings.glsl"

vec3 worldSunDirection(vec3 viewSunPosition, mat4 viewInverse) {
    // Iris transforms the celestial point with w=1, including view translation.
    vec3 sun = (viewInverse * vec4(viewSunPosition, 1.0)).xyz;
    float angle = radians(SUN_PATH_ROTATION);
    float c = cos(angle);
    float s = sin(angle);
    return normalize(vec3(sun.x, c * sun.y - s * sun.z, s * sun.y + c * sun.z));
}

#endif
