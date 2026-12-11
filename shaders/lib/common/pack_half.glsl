#ifndef PACK_HALF_GLSL
#define PACK_HALF_GLSL

// ===========================================================================
// Half-float pack/unpack utilities
// ===========================================================================

uint pack2HalfClampedU(float a, float b) {
    return packHalf2x16(
        vec2(clamp(a, -65504.0, 65504.0), clamp(b, -65504.0, 65504.0)));
}

#endif // PACK_HALF_GLSL
