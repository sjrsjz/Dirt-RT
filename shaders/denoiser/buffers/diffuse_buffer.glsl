#ifndef BUFFERS_DIFFUSE_BUFFER_GLSL
#define BUFFERS_DIFFUSE_BUFFER_GLSL

#include "/lib/buffers/addr.glsl"
#include "/denoiser/debug/debug_buffer.glsl"
#include "/lib/buffers/gbuffer.glsl"
#include "/denoiser/core/state.glsl"
#include "/lib/lighting/maxent_encode.glsl"

// ===========================================================================
// Binding 2 — DiffuseBuffer pack/unpack (uvec4 raw-integer storage)
// ===========================================================================
// N0 raw RT, N1 raw temporal history, N3 prepared raw reprojection.
// N2/N5 alternate geometry and frame tags. The current plane stages accepted
// coverage and the history q increment until temporal writes the new geometry.
// N4 first opaque surface, including transmissive background substitutions.
// N6/N7 alternate the final filtered packet. ray1 uses the writable parity
// for the reprojected final moments until publication replaces it.
// All optical states store eight FP16 lanes: moment, Y, chroma, RMS and q.

// Active eight-plane layout. Primary geometry remains in geomBuffer;
// diffuse geometry uses the same camera ray and its own F32 hit distance.
// DIF_N_HISTGEO/ALT = F32 distance + oct ray + oct normal + N_eff/frame stamp.
#define DIF_N_LIGHT    0u
#define DIF_N_HIST     1u
#define DIF_N_HISTGEO  2u
#define DIF_N_SWAP     3u
#define DIF_N_SURFACE          4u
#define DIF_N_HISTGEO_ALT      5u
#define DIF_N_DENOISED_A       6u
#define DIF_N_DENOISED_B       7u

uint diffuseHistoryGeometryWritePlaneForFrame(uint currentFrameId) {
    return (currentFrameId & 1u) == 0u
        ? DIF_N_HISTGEO : DIF_N_HISTGEO_ALT;
}

uint diffuseHistoryGeometryReadPlaneForFrame(uint currentFrameId) {
    return (currentFrameId & 1u) == 0u
        ? DIF_N_HISTGEO_ALT : DIF_N_HISTGEO;
}

uint diffuseDenoisedWritePlaneForFrame(uint currentFrameId) {
    return (currentFrameId & 1u) == 0u
        ? DIF_N_DENOISED_A : DIF_N_DENOISED_B;
}

uint diffuseDenoisedReadPlaneForFrame(uint currentFrameId) {
    return (currentFrameId & 1u) == 0u
        ? DIF_N_DENOISED_B : DIF_N_DENOISED_A;
}

uint diffuseHistoryGeometryWritePlane() {
    return diffuseHistoryGeometryWritePlaneForFrame(uint(frame_id));
}

uint diffuseDenoisedWritePlane() {
    return diffuseDenoisedWritePlaneForFrame(uint(frame_id));
}

// Version the history stamp for shader reloads that retain the buffers.
const uint diffuseHistoryStampSalt = 0x5b00u;

uint packDiffuseHistoryWeightStamp(float historyWeight) {
    if (!(historyWeight >= 0.0) || isinf(historyWeight)) historyWeight = 0.0;
    uint packedWeight = packHalf2x16(vec2(min(historyWeight, 65504.0), 0.0)) & 0xffffu;
    uint stamp = (uint(frame_id) & 0xffffu) ^ diffuseHistoryStampSalt;
    return packedWeight | (stamp << 16u);
}

bool unpackDiffusePreviousHistoryWeightForFrame(uint packed_,
        uint currentFrameId, out float historyWeight) {
    historyWeight = unpackHalf2x16(packed_).x;
    uint expectedStamp = ((currentFrameId - 1u) & 0xffffu) ^ diffuseHistoryStampSalt;
    return (packed_ >> 16u) == expectedStamp && historyWeight > 0.0
        && !isnan(historyWeight) && !isinf(historyWeight);
}

void writeDiffuseDenoisedCurrentRaw(uvec2 xy, uvec4 words) {
    diffuseBuffer.data[addr(diffuseDenoisedWritePlane(), xy)] = words;
}

uvec4 readDiffuseDenoisedCurrentRaw(uvec2 xy) {
    return diffuseBuffer.data[addr(diffuseDenoisedWritePlane(), xy)];
}

uvec4 readDiffuseDenoisedPreviousRawForFrame(uvec2 xy,
        uint currentFrameId) {
    return diffuseBuffer.data[addr(
        diffuseDenoisedReadPlaneForFrame(currentFrameId), xy)];
}

void writeDiffuseDenoisedReprojectionForFrame(uvec2 xy, uint frame,
        MomentState signal, float coverage, float qIncrease) {
    diffuseBuffer.data[addr(diffuseDenoisedWritePlaneForFrame(frame), xy)] =
        momentPack(signal);
    diffuseBuffer.data[addr(diffuseHistoryGeometryWritePlaneForFrame(frame), xy)] =
        uvec4(0xffffffffu, frame, floatBitsToUint(qIncrease),
            floatBitsToUint(clamp(coverage, 0.0, 1.0)));
}

void writeDiffuseDenoisedReprojectionInvalidForFrame(uvec2 xy, uint frame) {
    writeDiffuseDenoisedReprojectionForFrame(xy, frame, momentEmpty(), 0.0, 0.0);
}

vec2 readDiffuseReprojectionMetadata(uvec2 xy, uint frame) {
    uvec4 prepared = diffuseBuffer.data[
        addr(diffuseHistoryGeometryWritePlaneForFrame(frame), xy)];
    vec2 metadata = uintBitsToFloat(prepared.wz);
    float coverage = metadata.x;
    return prepared.x == 0xffffffffu && prepared.y == frame
        && coverage > 0.0 && coverage <= 1.0 ? metadata : vec2(0.0);
}

float readDiffuseReprojectionCoverage(uvec2 xy, uint frame) {
    return readDiffuseReprojectionMetadata(xy, frame).x;
}

bool readDiffuseDenoisedReprojectionForFrame(uvec2 xy, uint frame,
        out vec4 maxEntY, out vec2 CoCg, out float validCoverage) {
    MomentState history = momentRead(diffuseBuffer.data[
        addr(diffuseDenoisedWritePlaneForFrame(frame), xy)]);
    maxEntY = history.mean;
    CoCg = history.chroma;
    validCoverage = readDiffuseReprojectionCoverage(xy, frame);
    return momentValid(history) && validCoverage > 0.0 && validCoverage <= 1.0;
}

void writeDiffuseLightRT(uvec2 xy, MaxEntEncoding maxent, float rootMeanY2) {
    diffuseBuffer.data[addr(DIF_N_LIGHT, xy)] =
        momentPack(MomentState(maxent.maxEntY, maxent.CoCg, rootMeanY2, 1.0));
}

uvec4 readDiffuseLightRTRaw(uvec2 xy) {
    return diffuseBuffer.data[addr(DIF_N_LIGHT, xy)];
}

// Helper: write zero light (sky reset)
void writeDiffuseLightRTSky(uvec2 xy) {
    diffuseBuffer.data[addr(DIF_N_LIGHT, xy)] = uvec4(0u);
}

// ===========================================================================
// Current Geometry (first opaque hit along the primary camera ray)
// ===========================================================================

void readDiffusePrimaryGeometry(uvec2 xy, out vec3 position,
        out float distance) {
    distance = uintBitsToFloat(diffuseBuffer.data[addr(DIF_N_SURFACE, xy)].w);
    position = reconstructPrimaryRelativePosition(xy, distance);
}

// ===========================================================================
// N4 current diffuse-domain material and motion state
// ===========================================================================

uint encodeDiffuseNormalOct8(vec3 n) {
    n = normalize(n);
    vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0)
        p = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(p, vec2(0.0)));
    return packUnorm4x8(vec4(p * 0.5 + 0.5, 0.0, 0.0)) & 0xffffu;
}

vec3 decodeDiffuseNormalOct8(uint packedNormal) {
    vec2 p = unpackUnorm4x8(packedNormal & 0xffffu).xy * 2.0 - 1.0;
    vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0)
        n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0),
            greaterThanEqual(n.xy, vec2(0.0)));
    return normalize(n);
}

vec3 readDiffuseGeometryNormal(uvec2 xy) {
    uvec4 surface = diffuseBuffer.data[addr(DIF_N_SURFACE, xy)];
    uvec4 primary = readPrimaryGeometryWords(xy);
    // Preserve the original full-precision normal on ordinary primary hits.
    return surface.w == primary.w ? decodeNormalU(primary.x)
        : decodeDiffuseNormalOct8(surface.x >> 16u);
}

void writeDiffuseSurfaceInvalid(uvec2 xy) {
    diffuseBuffer.data[addr(DIF_N_SURFACE, xy)] =
        uvec4(0u, 0u, 0u, floatBitsToUint(-1.0));
}

// N4 keeps its geometry/depth contract for the denoiser. The other bits
// let ray7 shade the actual diffuse endpoint behind a transparent boundary.
// Roughness is clamped to [0, 1] (FP16 <= 0x3c00), leaving bits 14-15 free:
// bit 15 marks diffuse eligibility and bit 14 marks a water endpoint medium.
void writeDiffuseSurfaceDI(uvec2 xy, vec3 geometryNormal, vec3 macroNormal,
        float distance, float roughness, bool activeDiffuse, bool substituted,
        bool inWater, float specProbability) {
    uint flags = (packHalf2x16(vec2(clamp(roughness, 0.0, 1.0), 0.0)) & 0x3fffu)
        | (inWater ? 0x4000u : 0u)
        | (activeDiffuse ? 0x8000u : 0u);
    diffuseBuffer.data[addr(DIF_N_SURFACE, xy)] = uvec4(
        (encodeDiffuseNormalOct8(geometryNormal) << 16u) | flags,
        substituted ? encodeNormalU(geometryNormal) : floatBitsToUint(specProbability),
        substituted ? encodeNormalU(macroNormal) : 0u, floatBitsToUint(distance));
}

void writeDiffuseSurface(uvec2 xy, vec3 geometryNormal, float distance) {
    diffuseBuffer.data[addr(DIF_N_SURFACE, xy)] = uvec4(
        encodeDiffuseNormalOct8(geometryNormal) << 16u,
        0u, 0u, floatBitsToUint(distance));
}

// ===========================================================================
// N2 — History Geometry
// ===========================================================================

uint encodeDiffuseHistoryNormalU(vec3 n) {
    n = normalize(n);
    vec2 p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z < 0.0) p = (1.0 - abs(p.yx)) * vec2(p.x >= 0.0 ? 1.0 : -1.0, p.y >= 0.0 ? 1.0 : -1.0);
    return packSnorm2x16(clamp(p, vec2(-1.0), vec2(1.0)));
}

vec3 decodeDiffuseHistoryNormalU(uint packed_) {
    vec2 p = unpackSnorm2x16(packed_);
    vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

void writeDiffuseHistGeo(uvec2 xy, vec3 pos, vec3 geometryNormal, float historyWeight) {
    float distance = length(pos);
    vec3 primaryRay = distance > 1e-8 ? pos / distance : vec3(0.0, 0.0, -1.0);
    diffuseBuffer.data[addr(diffuseHistoryGeometryWritePlane(), xy)] = uvec4(
        floatBitsToUint(distance),
        encodeDiffuseHistoryNormalU(primaryRay),
        encodeDiffuseHistoryNormalU(geometryNormal),
        packDiffuseHistoryWeightStamp(historyWeight)
    );
}

void writeDiffuseHistGeoInvalid(uvec2 xy) {
    diffuseBuffer.data[addr(diffuseHistoryGeometryWritePlane(), xy)] = uvec4(
        floatBitsToUint(-1.0), 0u, 0u, packDiffuseHistoryWeightStamp(0.0));
}

uvec4 readDiffuseHistGeoRawForFrame(uvec2 xy, uint currentFrameId) {
    return diffuseBuffer.data[addr(
        diffuseHistoryGeometryReadPlaneForFrame(currentFrameId), xy)];
}

// ===========================================================================
// N3 — Prepared raw history before temporal; final filtered output lives in
// the current denoised parity plane (DIF_N_DENOISED_A/B).
// ===========================================================================
// .w = packHalf2x16(sqrt(E[Y^2]), q)

uvec4 readDiffuseSwapRaw(uvec2 xy) {
    return diffuseBuffer.data[addr(DIF_N_SWAP, xy)];
}

MaxEntEncoding readDiffuseFiltered(uvec2 xy) {
    MomentState signal = momentRead(readDiffuseDenoisedCurrentRaw(xy));
    return MaxEntEncoding(signal.mean, signal.chroma);
}

#endif // BUFFERS_DIFFUSE_BUFFER_GLSL
