#ifndef BUFFERS_PSR_BUFFER_GLSL
#define BUFFERS_PSR_BUFFER_GLSL

#include "/lib/buffers/addr.glsl"
#include "/lib/common/oct_encode.glsl"

// Refraction owns four PSR planes with unrelated semantics.
#define REFR_N_ENDPOINT  0u
#define REFR_N_SURFACE   1u
#define REFR_N_META      2u
#define REFR_N_TRANSPORT 3u

// ray3 publishes only PSR resolve metadata. The old refraction history planes
// are intentionally repurposed because refraction no longer has a standalone
// temporal/spatial denoiser.
struct PSRResolveData {
    vec3 endpointRelative;
    vec3 refractedDirection;
    vec3 geometryNormal;
    vec3 macroNormal;
    vec3 diffuseAlbedo;
    float roughness;
    float pathRoughness;
    vec3 transmittance;
    vec3 surfaceLight;
    int endpointMedium;
    bool endpointShaded;
    vec3 aerialRadiance;
    bool endpointValid;
    bool environment;
    bool screenCandidate;
};

// ray3 records the final segment's medium. ray7 can complete an off-screen
// endpoint in this plane without disturbing the PSR geometry or aerial term.
void writePSRTransport(uvec2 xy, PSRResolveData p) {
    refractBuffer.data[addr(REFR_N_TRANSPORT, xy)] = uvec4(
        packHalf2x16(clamp(p.transmittance.rg, vec2(0.0), vec2(8.0))),
        packHalf2x16(clamp(vec2(p.transmittance.b, p.surfaceLight.r),
            vec2(0.0), vec2(8.0, 65504.0))),
        packHalf2x16(clamp(p.surfaceLight.gb, vec2(0.0), vec2(65504.0))),
        uint(p.endpointMedium) | (p.endpointShaded ? 0x80000000u : 0u));
}

void writePSRResolve(uvec2 xy, PSRResolveData p) {
    uint flags = (p.endpointValid ? 1u : 0u)
        | (p.environment ? 2u : 0u)
        | (p.screenCandidate ? 4u : 0u);
    refractBuffer.data[addr(REFR_N_ENDPOINT, xy)] = uvec4(
        floatBitsToUint(p.endpointRelative),
        encodeNormalU(p.refractedDirection));
    refractBuffer.data[addr(REFR_N_SURFACE, xy)] = uvec4(
        encodeNormalU(p.geometryNormal), encodeNormalU(p.macroNormal),
        packHalf2x16(clamp(p.diffuseAlbedo.rg, vec2(0.0), vec2(65504.0))),
        packHalf2x16(clamp(vec2(p.diffuseAlbedo.b, p.roughness),
            vec2(0.0), vec2(65504.0))));
    vec3 aerial = clamp(p.aerialRadiance, vec3(0.0), vec3(65504.0));
    refractBuffer.data[addr(REFR_N_META, xy)] = uvec4(flags,
        floatBitsToUint(p.pathRoughness), packHalf2x16(aerial.rg),
        packHalf2x16(vec2(aerial.b, 0.0)));
    writePSRTransport(xy, p);
}

void writePSRResolveInvalid(uvec2 xy) {
    // Clearing REFR_N_META zeroes endpointValid, environment, screenCandidate
    // and aerialRadiance; readPSRResolve skips the other three planes when
    // flags == 0.
    refractBuffer.data[addr(REFR_N_META, xy)] = uvec4(0u);
}

PSRResolveData readPSRResolve(uvec2 xy) {
    uvec4 metadata = refractBuffer.data[addr(REFR_N_META, xy)];
    PSRResolveData p;
    p.aerialRadiance = vec3(unpackHalf2x16(metadata.z), unpackHalf2x16(metadata.w).x);
    p.endpointValid = (metadata.x & 1u) != 0u;
    p.environment = (metadata.x & 2u) != 0u;
    p.screenCandidate = (metadata.x & 4u) != 0u;
    p.pathRoughness = uintBitsToFloat(metadata.y);
    if (!p.endpointValid && !p.environment) {
        p.endpointRelative = vec3(0.0);
        p.refractedDirection = vec3(0.0, 0.0, -1.0);
        p.geometryNormal = vec3(0.0, 1.0, 0.0);
        p.macroNormal = vec3(0.0, 1.0, 0.0);
        p.diffuseAlbedo = vec3(0.0);
        p.roughness = 1.0;
        p.transmittance = vec3(1.0);
        p.surfaceLight = vec3(0.0);
        p.endpointMedium = 0;
        p.endpointShaded = false;
        return p;
    }

    uvec4 endpoint = refractBuffer.data[addr(REFR_N_ENDPOINT, xy)];
    uvec4 surface = refractBuffer.data[addr(REFR_N_SURFACE, xy)];
    uvec4 transport = refractBuffer.data[addr(REFR_N_TRANSPORT, xy)];
    vec2 albedoRG = unpackHalf2x16(surface.z);
    vec2 albedoBRoughness = unpackHalf2x16(surface.w);
    vec2 transRG = unpackHalf2x16(transport.x);
    vec2 transBLightR = unpackHalf2x16(transport.y);
    vec2 lightGB = unpackHalf2x16(transport.z);

    p.endpointRelative = uintBitsToFloat(endpoint.xyz);
    p.refractedDirection = decodeNormalU(endpoint.w);
    p.geometryNormal = decodeNormalU(surface.x);
    p.macroNormal = decodeNormalU(surface.y);
    p.diffuseAlbedo = max(vec3(albedoRG, albedoBRoughness.x), vec3(0.0));
    p.roughness = clamp(albedoBRoughness.y, 0.0, 1.0);
    p.transmittance = max(vec3(transRG, transBLightR.x), vec3(0.0));
    p.surfaceLight = max(vec3(transBLightR.y, lightGB), vec3(0.0));
    p.endpointMedium = int(transport.w & 0x7fffffffu);
    p.endpointShaded = (transport.w & 0x80000000u) != 0u;
    return p;
}

#endif
