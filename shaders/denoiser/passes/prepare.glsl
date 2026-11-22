#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/denoiser/core/geometry.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
layout(r32f) uniform writeonly image2D momentDiffuseDepth;
layout(rgba32ui) uniform writeonly uimage2D colorimg3;

vec3 momentDominantDirection(vec3 normal, vec3 ray, float roughness) {
    float factor = momentDominantFactor(clamp(abs(dot(normal, ray)), 0.0, 1.0), roughness);
    return normalize(mix(normal, reflect(ray, normal), factor));
}

void main() {
    uvec2 pixel = gl_GlobalInvocationID.xy;
    if (any(greaterThanEqual(pixel, resolution_global))) return;

    uvec4 primary = readPrimaryGeometryWords(pixel);
    float specularDistance = uintBitsToFloat(primary.w);
    float diffuseDistance = uintBitsToFloat(diffuseBuffer.data[addr(DIF_N_SURFACE, pixel)].w);
    vec3 ray = reconstructPrimaryRay(pixel);
    float viewCosine = -(mat3(rtModelView) * ray).z;

    // Diffuse uses the first opaque hit, possibly behind a transmissive
    // primary surface. Reflection always uses its own primary depth.
    float diffuseZ = diffuseDistance >= 0.0 && !isinf(diffuseDistance)
        ? max(diffuseDistance * viewCosine, 1e-4) : 0.0;
    imageStore(momentDiffuseDepth, ivec2(pixel), vec4(diffuseZ));
    uvec4 specular = uvec4(0u);
    if (specularDistance >= 0.0 && !isinf(specularDistance)) {
        float roughness = max(sqrt(clamp(unpackHalf2x16(primary.y & 0xffffu).x, 0.0, 1.0)),
            MOMENT_SPECULAR_ANGULAR_ROUGHNESS_FLOOR);
        vec3 axis = momentDominantDirection(decodeNormalU(primary.z), ray, roughness);
        float specularZ = max(specularDistance * viewCosine, 1e-4);
        specular = uvec4(floatBitsToUint(specularZ), encodeNormalU(axis),
            momentPackRoughness(roughness), 0u);
    }
    imageStore(colorimg3, ivec2(pixel), specular);
}
