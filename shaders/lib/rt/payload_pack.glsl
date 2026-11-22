#ifndef PAYLOAD_PACK_GLSL
#define PAYLOAD_PACK_GLSL

#ifndef BLOCK_WATER
#define BLOCK_WATER 1000
#define BLOCK_GLASS 1001
#define BLOCK_PORTAL 1002
#define BLOCK_ICE 1003
#endif

const uint ENTITY_INSTANCE_FLAG = 0x800000u;

uint rtGeometryKey(uint instance, uint geometryIndex) {
    return (instance & ENTITY_INSTANCE_FLAG) | ((instance & ~ENTITY_INSTANCE_FLAG) + geometryIndex);
}

uint rtGeometrySlot(uint key) {
    return key & ~ENTITY_INSTANCE_FLAG;
}

bool isTransmissiveBlock(int blockID) {
    return blockID == BLOCK_WATER || blockID == BLOCK_GLASS || blockID == BLOCK_ICE;
}

uint rtTransportClass(int blockID) {
    if (blockID == BLOCK_WATER) return 1u;
    if (blockID == BLOCK_GLASS) return 2u;
    if (blockID == BLOCK_PORTAL) return 3u;
    if (blockID == BLOCK_ICE) return 4u;
    return 0u;
}

const uint RT_SURFACE_SKIP_TRANSMISSIVE = 0x80000000u;

vec2 packSurfaceTraceCone(float width, float spread, bool skipTransmissive) {
    uint widthBits = floatBitsToUint(max(width, 0.0)) & ~RT_SURFACE_SKIP_TRANSMISSIVE;
    if (skipTransmissive) widthBits |= RT_SURFACE_SKIP_TRANSMISSIVE;
    return vec2(uintBitsToFloat(widthBits), max(spread, 0.0));
}

bool surfaceTraceSkipsTransmissive(vec2 cone) {
    return (floatBitsToUint(cone.x) & RT_SURFACE_SKIP_TRANSMISSIVE) != 0u;
}

const uint RT_SHADOW_INSIDE = 0x10000u;
const uint RT_SHADOW_MISSED = 0x20000u;

uint packSunShadowState(float distance, bool inside) {
    return packHalf2x16(vec2(distance, 0.0)) | (inside ? RT_SHADOW_INSIDE : 0u);
}

uint packSunShadowTransmission(vec3 transmittance, int blockID) {
    return packUnorm4x8(vec4(transmittance, float(rtTransportClass(blockID)) / 255.0));
}

vec3 unpackSunShadowTransmission(uint word, out int blockID) {
    vec4 value = unpackUnorm4x8(word);
    uint medium = word >> 24u;
    blockID = medium == 0u ? 0 : BLOCK_WATER + int(medium) - 1;
    return value.rgb;
}

#endif // PAYLOAD_PACK_GLSL
