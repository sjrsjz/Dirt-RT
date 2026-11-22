#version 430 core

#include "/lib/buffers/frame_data.glsl"
#include "/lib/buffers/buffer_io.glsl"
#include "/lib/constants.glsl"
#include "/lib/debug/view_ids.glsl"
#include "/lib/post_processing/tonemap.glsl"
#ifdef ATMOSPHERE_LUT
#include "/lib/atmosphere/integrate.glsl"
#endif
#if defined(VOLUMETRIC_FOG) && defined(ATMOSPHERE_LUT)
#include "/lib/volume_fog/composite.glsl"
#endif

in vec2 texCoord;

uniform sampler2D colortex0; // RT scene colour
uniform sampler2D colortex7; // entity/DH overlay colour (rgb)
uniform sampler2D colortex8; // linear depth:  >0 = entity (distance),
//               ==0 = no overlay

/* RENDERTARGETS: 0 */
layout(location = 0) out vec4 fragColor;

vec3 applyCameraVignette(vec3 hdrColor, vec2 uv) {
    vec3 direction = reconstructPrimaryRayNdc(uv * 2.0 - 1.0);
    float cosine = (mat3(rtModelView) * direction).z;
    float cosSquared = cosine * cosine;

    // Strength zero is the disabled state; one applies the ideal cos^4 law.
    float lensFalloff = mix(1.0, cosSquared * cosSquared,
        CAMERA_VIGNETTE_STRENGTH);
    return hdrColor * lensFalloff;
}

void main() {
    uvec2 xy = uvec2(gl_FragCoord.xy);
    vec4 scene = texture(colortex0, texCoord);
#if DEBUG_VIEW_VARIANCE_DIAGNOSTIC
    fragColor = vec4(scene.rgb, 1.0);
    return;
#endif
    float marker = texture(colortex8, texCoord).r; // magnitude = linear depth

    // --- No overlay at this pixel ---
    if (abs(marker) < 1e-6) {
        fragColor = vec4(applyCameraVignette(scene.rgb, texCoord), 1.0);
        return;
    }

    vec4 entity = texture(colortex7, texCoord);

    // --- Read RT linear depth (world-space hit distance from camera) ---
    float rtDist = readPrimaryDistance(xy);

    vec3 composited = scene.rgb;
    // Both depths are linear distances. A sky miss always exposes the overlay.
    if (rtDist < -0.5 || marker <= rtDist) {
        vec3 overlay = entity.rgb * div_avgExposure;
#if defined(ATMOSPHERE_LUT) && DEBUG_VIEW == DEBUG_VIEW_OUTPUT_COMPOSITE
        if (eye_medium_global == 0u && world_type_global == WORLD_OVERWORLD
                && atmosphereLuts.ready == ATMOSPHERE_READY) {
            vec3 direction = reconstructPrimaryRay(xy);
#ifdef VOLUMETRIC_FOG
            if (fogFrameReady()) {
                overlay = compositeFogSurface(overlay, xy, direction, marker);
            } else
#endif
            {
                AtmosphereAerial aerial = sampleCameraAtmosphere(camPos.y, direction, marker);
                overlay = exp(-aerial.opticalDepth) * overlay + aerial.radiance;
            }
        }
#endif
        composited = mix(scene.rgb, overlay, entity.a);
    }
    fragColor = vec4(applyCameraVignette(composited, texCoord), 1.0);
}
