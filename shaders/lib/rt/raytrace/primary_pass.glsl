#ifndef DIRT_RT_RAYTRACE_PRIMARY_PASS_GLSL
#define DIRT_RT_RAYTRACE_PRIMARY_PASS_GLSL

// Primary visibility pass and shared surface publication.

#if defined(PRIMARY_GBUFFER_PASS)
void TracePrimaryGBuffer(uvec2 xy, vec3 ro, vec3 rd) {
    uint eyeMedium = cam.flags & 3u;
    bool inside = eyeMedium != 0u;
    vec4 fogColor = eyeMedium == 2u
        ? vec4(0.0, 0.05, 0.075, 0.1) * 5.0 : vec4(0.0, 0.325, 0.295, 0.3);
    vec3 globalEmission = eyeMedium == 2u
        ? vec3(1.0, 0.25, 0.05) * 10.0 : vec3(0.0);

    FirstBounceData fb = initFirstBounceData(ro, rd);
    material surf = newMaterial(vec3(0.0), vec3(0.0), vec2(0.0),
            vec4(1.0, 0.0, 0.0, 0.0), vec3(0.0));

    SurfaceRayPayload hit = traceSurfaceRay(ro, rd);
    float t = hit.distance;
    if (t < -0.5) {
        fb.t = -1.0;
        fb.absorption = inside ? vec3(0.0) : vec3(1.0);
    } else {
        vec3 hitPosition = ro + rd * t;
        vec4 primaryMotion = getPrimarySurfaceMotion(hit);
        fb.surfaceMotion = primaryMotion.xyz;
        fb.motionValid = primaryMotion.w;

        SurfaceGeometry geometry = loadSurfaceGeometry(hit);
        Material surfaceMat = evaluateMaterial(hit, geometry, ro, rd, 0u);
        vec3 geomN = geometry.normal;
        vec3 geometryNormal = faceforward(geomN, geomN, rd);
        vec3 macroNormal = surfaceMat.macroNormal;
        surf = materialFromEvaluated(surfaceMat, geometry.blockID);
        int materialID = getMaxEntMaterialID(geometry);
        markRadianceCacheGeometryHit(xy, hitPosition, geometryNormal);

        float surfaceIor = transportIorFromMaterial(surf);
        float nI = inside ? surfaceIor : 1.0;
        float nO = inside ? 1.0 : surfaceIor;
        int cameraMediumBlockID = eyeMedium == 1u ? BLOCK_WATER : 0;
        MediumResult medium = evalCameraMedium(t, rd, ro.y, inside,
            cameraMediumBlockID, fogColor, globalEmission);
        recordFirstBounceGBuffer(hitPosition, ro, macroNormal,
            geometryNormal, macroNormal, surf, materialID, rd, rd, t,
            nI, nO, -1, medium.emission, medium.absorption, fb);
    }

    writePrimarySurfaceGBuffer(xy, fb, surf, ro);
    if (fb.t > -0.5) {
        RtCameraMatrices currentCamera = buildRtCameraMatrices(vec2(gl_LaunchSizeEXT.xy));
        vec3 cameraDelta = ro - prevRaytracingCamPos - fb.surfaceMotion;
        prepareSpecularDenoisedSurfaceReprojection(xy, fb.p - ro,
            fb.geometry_n, uint(max(fb.materialID, 0)), cameraDelta,
            fb.motionValid, rtViewProjection, currentCamera.viewProjection);
    } else {
        writeMaxEntSpecularPreparedSurfaceDenoisedInvalid(xy);
    }
}
#endif

#endif // DIRT_RT_RAYTRACE_PRIMARY_PASS_GLSL
