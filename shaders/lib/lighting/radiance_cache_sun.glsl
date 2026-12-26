#ifndef DIRT_RT_RC_SUN_GLSL
#define DIRT_RT_RC_SUN_GLSL

// The probe records only scene transmission along the center direction.
// Evaluate atmospheric extinction at the receiver using the current sun.
// The soft disc in sky.glsl integrates to Sun (mean coverage 5/8).
bool rcSunAboveHorizon(float y, vec3 wi) {
    #if END_SKYBOX == 1
    if (skyWorldType == WORLD_THE_END) return false;
    #endif
    #ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut && wi.y < atmosphereHorizon(atmosphereAltitude(y))) return false;
    #endif
    return true;
}

vec3 rcSolarIrradiance(vec3 transmission, float y, vec3 wi) {
    if (!any(greaterThan(transmission, vec3(0.0))) || !rcSunAboveHorizon(y, wi))
        return vec3(0.0);
    return transmission * Sun * skyDiscTransmittance(y, wi.y);
}

vec3 rcDiffuseSun(vec3 transmission, vec3 n, vec3 ng, float y) {
    vec3 wi = skySunDirection();
    float NoL = dot(n, wi);
    if (NoL <= 0.0 || dot(ng, wi) <= 0.0) return vec3(0.0);
    return rcSolarIrradiance(transmission, y, wi) * (NoL / PI);
}

vec3 radianceCacheDiffuseIncident(RadianceCache cache, vec3 n, vec3 ng, float y) {
    return rcIndirectIncident(cache.moments, n) + rcDiffuseSun(cache.sunTransmittance, n, ng, y);
}

#endif
