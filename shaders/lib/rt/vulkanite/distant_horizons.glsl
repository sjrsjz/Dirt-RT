#ifndef VULKANITE_DISTANT_HORIZONS_GLSL
#define VULKANITE_DISTANT_HORIZONS_GLSL

// Requires GL_EXT_nonuniform_qualifier and rt.distantHorizons. Geometry slots share
// the regular storage-buffer descriptor array, but DH vertices are six uints each.
const uint VLT_DH_FLAG = 0x400000u;
const uint VLT_DH_WATER = 12u;
layout(std430, set = 1, binding = 0) readonly buffer VltDhMesh {
    uint words[];
} vltDhMeshes[];
layout(std430, set = 0, binding = 11) readonly buffer VltDhCoverage {
    ivec2 columns[];
} vltDhCoverage;
layout(std430, set = 0, binding = 12) readonly buffer VltDhTiles {
    uint count;
    uint pixels[];
} vltDhTiles;

bool vltDhCovered(vec3 worldPosition, vec3 faceNormal) {
    // Classify boundary faces using a point inside their owning block.
    ivec2 c = ivec2(floor((worldPosition.xz - faceNormal.xz * 0.02) / 16.0));
    uint mask = uint(vltDhCoverage.columns.length()) - 1u;
    uint index = (uint(c.x) * 0x9e3779b1u ^ uint(c.y) * 0x85ebca77u) & mask;
    for (uint i = 0u; i <= mask; ++i) {
        ivec2 candidate = vltDhCoverage.columns[index];
        if (candidate.x == int(0x80000000u)) return false;
        if (all(equal(c, candidate))) return true;
        index = (index + 1u) & mask;
    }
    return false;
}

struct VltDhVertex {
    vec3 position;
    vec2 uv;
    vec4 color;
    vec2 light;
    uint info;
    bool model;
};

VltDhVertex vltDhVertex(uint slot, uint vertex) {
    uint start = vertex * 6u;
    uint xy = vltDhMeshes[nonuniformEXT(slot)].words[start];
    uint zm = vltDhMeshes[nonuniformEXT(slot)].words[start + 1u];
    uint offsets = vltDhMeshes[nonuniformEXT(slot)].words[start + 4u];
    uint uv = vltDhMeshes[nonuniformEXT(slot)].words[start + 5u];
    VltDhVertex v;
    v.model = (offsets & 0x1000000u) != 0u;
    vec3 pos = vec3(xy & 65535u, xy >> 16u, zm & 65535u);
    if (v.model) pos -= vec3(greaterThan(pos, vec3(32767.0))) * 65536.0;
    v.position = pos + unpackUnorm4x8(offsets).xyz * (255.0 / 256.0);
    v.uv = unpackUnorm4x8(uv).xy;
    v.color = unpackUnorm4x8(vltDhMeshes[nonuniformEXT(slot)].words[start + 2u]);
    v.light = vec2((zm >> 16u) & 15u, (zm >> 20u) & 15u) / 15.0;
    v.info = vltDhMeshes[nonuniformEXT(slot)].words[start + 3u];
    return v;
}

vec2 vltDhBoxUv(vec3 p, uint face) {
    if (face == 0u) return vec2(p.x, -p.z);
    if (face == 1u) return p.xz;
    if (face == 2u) return -p.xy;
    if (face == 3u) return vec2(p.x, -p.y);
    if (face == 4u) return vec2(p.z, -p.y);
    return -p.zy;
}

struct VltDhHit {
    vec4 color;
    vec3 normal;
    vec2 light;
    uint materialId;
    uint tile;
};

VltDhHit vltDhLoad(uint geometry, uint primitive, vec2 bary) {
    uint slot = geometry & 0x3fffffu;
    uint base = (primitive >> 1u) * 4u;
    uint corner = base + 1u + (primitive & 1u);
    VltDhVertex a = vltDhVertex(slot, base);
    VltDhVertex b = vltDhVertex(slot, corner);
    VltDhVertex c = vltDhVertex(slot, corner + 1u);
    vec3 w = vec3(1.0 - bary.x - bary.y, bary);
    uint face = min((a.info >> 8u) & 255u, 5u);
    const vec3 normals[6] = vec3[6](vec3(0,-1,0), vec3(0,1,0), vec3(0,0,-1),
        vec3(0,0,1), vec3(-1,0,0), vec3(1,0,0));
    VltDhHit hit;
    hit.normal = normals[face];
    if (a.model) {
        vec3 n = cross(b.position - a.position, c.position - a.position);
        if (dot(n, n) > 1e-12) hit.normal = normalize(dot(n, hit.normal) < 0.0 ? -n : n);
    }
    hit.materialId = a.info & 255u;
    hit.tile = a.info >> 16u;
    hit.color = a.color * w.x + b.color * w.y + c.color * w.z;
    hit.light = a.light * w.x + b.light * w.y + c.light * w.z;
    if (hit.tile != 0u && hit.tile < vltDhTiles.count) {
        vec2 uv = a.model ? a.uv * w.x + b.uv * w.y + c.uv * w.z
            : vltDhBoxUv(a.position * w.x + b.position * w.y + c.position * w.z, face);
        uvec2 texel = uvec2(fract(uv) * 16.0);
        vec4 ratio = unpackUnorm4x8(vltDhTiles.pixels[hit.tile * 256u + texel.y * 16u + texel.x]);
        hit.color *= vec4(2.0 * ratio.rgb, ratio.a);
    }
    hit.color = clamp(hit.color, 0.0, 1.0);
    return hit;
}
#endif
