#ifndef DATA_GLSL
#define DATA_GLSL

// Vulkanite's 40-byte vertex. Pair its adjacent 32-bit fields at their
// existing offsets so hot hit shaders can use native 32/64-bit SSBO reads.
struct Vertex {
    uvec2 position;
    uvec2 colorAndUV;
    uvec2 lightAndMidUV;
    uvec2 tangentAndNormal;
    uvec2 blockAndMidBlock;
};

struct Quad {
    Vertex vertices[4];
};


#endif // DATA_GLSL
