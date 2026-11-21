layout(std430, set = 3, binding = 2) buffer DiffuseBuffer {
    uvec4 data[];  // raw uint storage — no implicit float interpretation
} diffuseBuffer;

layout(std430, set = 3, binding = 3) buffer ReflectBuffer {
    uvec4 data[];
} reflectBuffer;
