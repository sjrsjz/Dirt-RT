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
    return exp2(-max(b_Q * (P - originY) * t
                    - 0.5 * b_Q * t * t * directionY, 0.0) * LOG2_E);
}

MediumResult evalMedium(float t, vec3 rd_i, float ro_i_y, bool inside,
    int mediumBlockID, vec3 mediumTint, float mediumExtinctionWeight,
    bool inLava) {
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
            // fog model without holding 7 floats live across traceRayEXT.
            vec3 fogExtinction = inLava ? vec3(0.25, 0.375, 0.5) : vec3(0.325, 0.295, 0.3);
            vec3 fogEmission = inLava ? vec3(10.0, 2.5, 0.5) : vec3(0.0);
            m.absorption = exp2(-t * fogExtinction * LOG2_E);
            m.emission = (1.0 - m.absorption)
                / (fogExtinction + 1e-5) * fogEmission;
        }
    } else {
        m.absorption = outsideMediumTransmittance(t, ro_i_y, rd_i.y);
        m.emission = vec3(0.0);
    }
    return m;
}

MediumResult evalCameraMedium(float t, vec3 direction, float worldY, bool inside,
        int mediumBlockID, bool inLava) {
#ifdef ATMOSPHERE_LUT
    if (!inside && useAtmosphereLut) {
        AtmosphereAerial aerial = sampleCameraAtmosphere(worldY, direction, t);
        return MediumResult(exp(-aerial.opticalDepth), aerial.radiance);
    }
#endif
    return evalMedium(t, direction, worldY, inside,
        mediumBlockID, vec3(1.0), 0.0, inLava);
}

#endif // DIRT_RT_LIB_RT_RAYTRACE_MEDIUM_GLSL
