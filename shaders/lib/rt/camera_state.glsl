#ifndef RT_CAMERA_STATE_GLSL
#define RT_CAMERA_STATE_GLSL

#include "/lib/buffers/frame_data.glsl"
#include "/lib/rt/mipmap.glsl"

layout(std430, binding = 0) uniform CameraInfo {
    vec3 corners[4];
    mat4 viewInverse;
    uint frameId;
    uint flags;
    uint world_type;
    float dhFarPlane; // Vulkanite byte 140, zero when DH rendering is inactive.
} cam;

float rtTraceDistance() {
    #if defined(VULKANITE_DH) && RT_DH
    if (cam.dhFarPlane > 0.0) return cam.dhFarPlane;
    #endif
    return RT_MAX_TRACE_DISTANCE;
}

struct RtCameraMatrices {
    mat4 modelView;
    mat4 viewProjection;
    vec4 projectionParams;
    mat3 rayDirections;
};

RtCameraMatrices buildRtCameraMatrices(vec2 launchResolution) {
    // Vulkanite unprojects the near plane after Minecraft applies view bob.
    // Its edges can rotate and shear in the native camera's view space.
    mat3 viewToWorld = mat3(cam.viewInverse);
    vec3 halfRight = viewToWorld * (0.5 * (cam.corners[1] - cam.corners[0]));
    vec3 halfUp = viewToWorld * (0.5 * (cam.corners[2] - cam.corners[0]));
    vec2 jitterNdc = 2.0 * rtTaaJitter(cam.frameId)
        / max(launchResolution, vec2(1.0));
    vec3 center = viewToWorld * cam.corners[0]
        + halfRight * (1.0 + jitterNdc.x) + halfUp * (1.0 + jitterNdc.y);

    vec3 plane = cross(halfRight, halfUp);
    float invArea = inversesqrt(dot(plane, plane));
    vec3 normal = plane * invArea;
    vec3 right = normalize(halfRight);
    vec3 up = cross(normal, right);

    // Dual basis of the same ray plane. Clip W is the signed forward depth.
    vec3 clipX = cross(center, halfUp) * invArea;
    vec3 clipY = cross(halfRight, center) * invArea;
    vec3 clipW = -normal;
    float zNear = dot(clipW, center);
    float zFar = rtTraceDistance();
    float depthScale = (zFar + zNear) / (zFar - zNear);
    float depthOffset = -(2.0 * zFar * zNear) / (zFar - zNear);

    RtCameraMatrices result;
    result.modelView = mat4(transpose(mat3(right, up, normal)));
    result.viewProjection = transpose(mat4(vec4(clipX, 0.0), vec4(clipY, 0.0),
        vec4(clipW * depthScale, depthOffset), vec4(clipW, 0.0)));
    result.projectionParams = vec4(dot(clipX, right), dot(clipY, up),
        dot(clipX, normal), dot(clipY, normal));
    result.rayDirections = mat3(halfRight, halfUp, center);
    return result;
}

// Called only by ray4's sole active invocation, after every full-screen path
// pass has stopped reading the previous state and before post processing reads
// the current state.
void publishRtCameraState(RtCameraMatrices current) {
    rtPrevViewProjection = rtViewProjection;
    rtModelView = current.modelView;
    rtViewProjection = current.viewProjection;
    rtInverseViewProjection = inverse(current.viewProjection);
    rtProjectionParams = current.projectionParams;
    rtTaaJitterPrev = rtTaaJitterCur;
    rtTaaJitterCur = rtTaaJitter(cam.frameId);
    world_type_global = int(cam.world_type);
    frame_id = int(cam.frameId);
    eye_medium_global = cam.flags & 3u;
    camPos = cam.viewInverse[3].xyz;
    camX_global = -normalize(current.rayDirections[0]);
    camY_global = -normalize(current.rayDirections[1]);
}

#endif
