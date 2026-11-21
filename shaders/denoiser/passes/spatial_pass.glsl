#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"

layout(local_size_x = 16, local_size_y = 16) in;
#if MOMENT_PROBE
const vec2 workGroupsRender = vec2(0.25, 0.25);
uniform usampler2D momentProbeGuideSampler;
#else
#include "/denoiser/core/full_guide.glsl"
#endif

#if MOMENT_READ_4
uniform usampler2D colortex4;
layout(rgba32ui) uniform writeonly uimage2D colorimg5;
#define MOMENT_SIGNAL_TEXTURE colortex4
#define MOMENT_SIGNAL_OUTPUT colorimg5
#else
uniform usampler2D colortex5;
layout(rgba32ui) uniform writeonly uimage2D colorimg4;
#define MOMENT_SIGNAL_TEXTURE colortex5
#define MOMENT_SIGNAL_OUTPUT colorimg4
#endif

uvec4 momentLoadGuide(ivec2 p) {
#if MOMENT_PROBE
    return texelFetch(momentProbeGuideSampler, p, 0);
#else
    return momentLoadFullGuide(p);
#endif
}

uvec4 momentLoadSignal(ivec2 p) {
    return texelFetch(MOMENT_SIGNAL_TEXTURE, p, 0);
}

#include "/denoiser/core/spatial.glsl"

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = ivec2(resolution_global);
#if MOMENT_PROBE
    size = (size + 3) / 4;
#endif
    if (!momentInside(p, size)) return;
    imageStore(MOMENT_SIGNAL_OUTPUT, p, momentSpatialFilter(p, size));
}
