#ifndef FRAME_DATA_GLSL
#define FRAME_DATA_GLSL
#include "/lib/constants.glsl"

layout(std430, set = 3, binding = 1) buffer FrameData {
    // 光线追踪推导矩阵 (单源, 无 Iris 混合, 供重投影)
    mat4 rtModelView;                       // 当前帧世界→视图旋转

    // Published once by ray4 after all full-screen path passes. Before that
    // point these fields remain the stable previous-frame camera state.
    mat4 rtViewProjection, rtPrevViewProjection;
    mat4 rtInverseViewProjection;

    vec3 lightDir_global;
    float avgExposure;
    vec3 camPos;
    float div_avgExposure;
    vec3 camX_global;
    float time_global;
    vec3 camY_global;
    float dTime_global;
    vec3 prevRaytracingCamPos;   // 光线追踪相机位置 (上一帧: auto_exposure.glsl 写, 供时域 cameraDelta)
    float rainStrength_global;
    uvec2 resolution_global;
    int world_type_global;
    int frame_id;
    // Camera-side refractive medium used by the primary reflection lobe.
    // Keeping this in FrameData lets the deferred MaxEnt decoder evaluate the
    // exact same dielectric Fresnel branch as the ray-generation pass.
    uint eye_medium_global;
    float wetStrength_global;
    float wetness_global;
    uint reservedFrameData0;
    // Exposure is split into the fast optical pupil response and the slower
    // retinal/neural response. Their product is avgExposure.
    float pupilExposure;
    float neuralExposure;
    // Diagonal lens scales and offsets in the rectified RT view. Ray
    // reconstruction and frustum clipping use the full matrices above.
    vec4 rtProjectionParams;
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
    uvec2 solarFogFrame;
    uvec2 solarFogPrevFrame;
    uvec2 solarShadowImageFrame;
    vec2 solarFogWarpCenter;
    uvec2 solarFogWarpFrame;
#endif
    // Current and previous sub-pixel TAA jitter in RT pixel units [-0.5, 0.5],
    // plus previous frame's exposure for exposure-consistent TAA history reuse.
    vec2 rtTaaJitterCur;
    vec2 rtTaaJitterPrev;
    float prevAvgExposure;
    float taaReserved0;
};

#endif // FRAME_DATA_GLSL
