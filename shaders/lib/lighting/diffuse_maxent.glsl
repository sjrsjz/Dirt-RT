#ifndef DIRT_RT_DIFFUSE_MAXENT_GLSL
#define DIRT_RT_DIFFUSE_MAXENT_GLSL

#include "/lib/lighting/maxent_encode.glsl"
#if EON_ENABLED
#include "/lib/lighting/eon.glsl"
#endif

bool useHemisphereDiffuseDecoderAt(float pixelX, float width) {
#if DIFFUSE_CLOSURE_COMPARE
    return pixelX >= DIFFUSE_CLOSURE_COMPARE_SPLIT * width;
#else
    return DIFFUSE_CLOSURE == 1;
#endif
}

vec3 projectDiffuseLighting(MaxEntEncoding encoded, vec3 normal, vec3 Ng,
        vec3 incidentRay, float ggxAlpha, vec3 diffuseAlbedo, bool hemisphere) {
#if EON_ENABLED
    // The albedo enters EON's nonlinear response. The scene stores GGX alpha.
    vec3 wo = -normalize(incidentRay);
    if (hemisphere && ggxAlpha <= 1e-12) {
        if (dot(normal, wo) <= 0.0) return vec3(0.0);
        return project_hemisphere_irradiance(encoded, Ng, normal)
            * diffuseAlbedo / PI;
    }
    vec3 projected = eon_project_maxent(encoded.maxEntY, encoded.CoCg,
        normal, wo, sqrt(clamp(ggxAlpha, 0.0, 1.0)), diffuseAlbedo);
    if (hemisphere) {
        float omega = encoded.maxEntY.w;
        if (omega <= 1e-8) return vec3(0.0);
        // Unit energy keeps the response ratio well conditioned in dim light.
        vec4 unitMoment = vec4(encoded.maxEntY.xyz / omega, 1.0);
        float sphereIrradiance = maxent_irradiance(unitMoment, normal);
        float hemisphereIrradiance = maxent_hemisphere_irradiance(
            unitMoment, Ng, normal);
        // Apply the hemisphere cosine while retaining EON's fitted roughness response.
        projected *= hemisphereIrradiance / max(sphereIrradiance, 1e-12);
    }
    return projected;
#else
    if (hemisphere)
        return project_hemisphere_irradiance(encoded, Ng, normal) * diffuseAlbedo;
    return project_maxent_irradiance(encoded, normal) * diffuseAlbedo;
#endif
}

#endif // DIRT_RT_DIFFUSE_MAXENT_GLSL
