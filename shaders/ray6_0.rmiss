#version 460 core
#extension GL_EXT_ray_tracing : require

layout(location = 6) rayPayloadInEXT float blockerDistance;

void main() {
    blockerDistance = gl_RayTmaxEXT;
}
