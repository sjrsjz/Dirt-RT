#ifndef DIRT_RT_LIB_RT_RAYTRACE_MEDIUM_GLSL
#define DIRT_RT_LIB_RT_RAYTRACE_MEDIUM_GLSL

// Segment attenuation and emission in the currently occupied medium.

// ===========================================================================
// Volumetric Medium
// ===========================================================================

vec3 outsideMediumTransmittance(float t, float originY, float directionY) {
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) return atmosphereSegmentTransmittance(originY, directionY, t);
#endif
    return exp2(-max(b_Q * (b_P.x - originY) * t
                    - 0.5 * b_Q * t * t * directionY, 0.0) * LOG2_E);
}

MediumResult evalMedium(float t, vec3 rd_i, float ro_i_y, bool inside,
    int mediumBlockID, vec3 mediumTint, float mediumExtinctionWeight,
    vec4 fogColor, vec3 globalEmission) {
    MediumResult m;
    if (inside) {
        if (mediumBlockID == BLOCK_WATER
                || mediumBlockID == BLOCK_GLASS
                || mediumBlockID == BLOCK_ICE) {
            m.absorption = mediumVolumeTransmittance(t, mediumBlockID,
                mediumTint, mediumExtinctionWeight);
            m.emission = vec3(0.0);
        } else {
            // Non-block camera media (currently lava) retain their emissive
            // fog model.
            m.absorption = exp2(-t * fogColor.yzw * LOG2_E);
            m.emission = (1.0 - m.absorption)
                / (fogColor.yzw + 1e-5) * globalEmission;
        }
    } else {
        m.absorption = outsideMediumTransmittance(t, ro_i_y, rd_i.y);
        m.emission = vec3(0.0);
    }
    return m;
}

MediumResult evalCameraMedium(float t, vec3 direction, float worldY, bool inside,
        int mediumBlockID, vec4 fogColor, vec3 globalEmission) {
#ifdef ATMOSPHERE_LUT
    if (!inside && useAtmosphereLut) {
        AtmosphereAerial aerial = sampleCameraAtmosphere(worldY, direction, t);
        return MediumResult(exp(-aerial.opticalDepth), aerial.radiance);
    }
#endif
    return evalMedium(t, direction, worldY, inside,
        mediumBlockID, vec3(1.0), 0.0, fogColor, globalEmission);
}

#endif // DIRT_RT_LIB_RT_RAYTRACE_MEDIUM_GLSL
