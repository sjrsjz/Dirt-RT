#ifndef SETTINGS_GLSL
#define SETTINGS_GLSL


#if defined(MC_GL_NV_gpu_shader5)
    #extension GL_NV_gpu_shader5 : require
#elif defined(MC_GL_AMD_gpu_shader_half_float)
    #extension GL_AMD_gpu_shader_half_float : require
#else
    #error "Dirt RT requires either GL_NV_gpu_shader5 or GL_AMD_gpu_shader_half_float."
#endif


// ===========================================================================
// Dirt RT — Shader Settings
// ===========================================================================
// All adjustable parameters are defined here with Iris-compatible #[...] hints.
// Iris reads these defines & comments to auto-generate the settings UI.
// ===========================================================================

// -- Ray Tracing --
#define RT_DH 1 // Trace Distant Horizons terrain up to the DH far plane. [0 1]
#define RAY_BOUNCES 5 // Max ray bounces before termination. Higher = better image quality, lower FPS. [2 3 4 5 6 7]
#define TERRAIN_LIGHT_BVH // Importance sample emissive terrain on the first surface and during probe updates (requires Vulkanite LightBVH).
#define TERRAIN_DI_RIS_CANDIDATES 4 // Primary diffuse and reflection proposals per shadow ray. 0 disables only primary terrain NEE. [0 1 2 3 4 6 8]
#define TERRAIN_DI_RIS_STRENGTH 1.0 // Strength of the reprojected denoised lobe when scoring terrain-light proposals. [0.0 0.1 0.25 0.5 0.75 1.0]
#define PATH_GUIDING_STRENGTH 0.75 // Total guided mixture strength. Cache probes split this probability between stable MaxEnt and validated RIS proposals while retaining at least 10% uniform sampling. [0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.75 0.8 0.85 0.9 0.925 0.95 0.975 0.99 0.999]
#define SPECULAR_PATH_GUIDING_STRENGTH 0.0 // Previous denoised q*Li guiding strength for primary non-delta reflection paths. The actual probability is reduced by directional concentration and valid reprojection coverage, then capped at 0.75. [0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.75]
#define SUN_PATH_ROTATION 30.0 // Latitude-like sun path tilt. 30 degrees is the clear-sky spring reference used by the atmosphere calibration. [0 15 30 45 60 75 90]
#define ATMOSPHERE_LUT // Physically based Overworld atmosphere and aerial perspective.
#define VOLUMETRIC_FOG // Half-resolution solar single scattering in Overworld air.
#define VOLUMETRIC_FOG_EXTINCTION 0.0025 // Clear-weather fog extinction per block at or below sea level. [0.0005 0.001 0.0015 0.0025 0.004 0.006 0.009]
#define VOLUMETRIC_FOG_DISTANCE 128.0 // Fog radius across the sun axis and away from the sun, in blocks. [48.0 64.0 96.0 128.0 192.0 256.0]
#define END_SKYBOX 0 // End skybox rendering. 1 = custom rune-ring skybox with FBM nebula background (higher GPU cost). 0 = fall back to atmospheric scattering + NEE (faster). [0 1]

// -- Material --
#define RT_ENTITY_PBR 1 // Use entity LabPBR maps from Vulkanite. [0 1]
#define EON_ENABLED 1 // Enable energy-preserving Oren--Nayar rough diffuse. 0 keeps the legacy Disney/Lambert reconstruction. [0 1]
#define DIFFUSE_CLOSURE 0 // Directional-moment decoder: sphere or geometric hemisphere. [0 1]
#define DIFFUSE_CLOSURE_COMPARE 0 // Compare sphere on the left and hemisphere on the right, using identical moments. [0 1]
#define DIFFUSE_CLOSURE_COMPARE_SPLIT 0.5 // Horizontal location of the comparison boundary. [0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0]
#define EMISSION_INTENSITY 5 // Multiplier for LabPBR emissive-material brightness. [1 2 3 4 5 6 7 8 9 10 11 12 13 14 15]
#define REFRACTIVE_INDEX 1.33 // Water Index of Refraction (IOR). Affects caustics, underwater distortion and specular. [1.30 1.31 1.32 1.33 1.34 1.35 1.36 1.37 1.38 1.39 1.40 1.41 1.42 1.43 1.44 1.45 1.46 1.47 1.48 1.49 1.50]
#define GLASS_REFRACTIVE_INDEX 1.52 // Glass Index of Refraction (IOR). Kept separate from water throughout reflection, BTDF and PSR. [1.40 1.42 1.45 1.47 1.50 1.52 1.55 1.60 1.65 1.70]
#define MAX_WETNESS 0.4 // Maximum surface wetness from rain or water. Controls porous darkening and roughness without altering substrate F0. [0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0]
#define POM_ENABLED 1 // Enable Parallax Occlusion Mapping (POM) for detailed surface displacement on the first ray hit. 0 = off (better FPS), 1 = on (better visuals). [0 1]

// -- POM Quality --
#define POM_STEPS 32 // POM linear ray-marching steps. Higher = sharper displacement, lower = faster. [8 16 24 32 48 64]
#define POM_DEPTH 0.25 // POM displacement depth scale. Higher values produce deeper apparent surface relief. [0.05 0.1 0.15 0.2 0.25 0.35 0.5 0.75 1.0]
#define BINARY_SEARCH_STEPS 6 // POM binary refinement iterations after linear search. Higher = more precise surface intersection. [0 2 4 6 8 12]

// -- Sparse Radiance Cache --
#define RADIANCE_CACHE_SCREEN_L1 1 // Reuse previous diffuse (EON) and rough reflection moments at the first secondary hit. [0 1]
#define RADIANCE_CACHE_SCREEN_SPECULAR_THRESHOLD 0.50 // Minimum local GGX alpha for screen-space reflection reuse. 0 disables only specular L1. [0.0 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.0]
#define RADIANCE_CACHE_PROBE_NEE 1 // Pair uniform probe rays with one LightBVH sample at the probe origin. [0 1]
#define RADIANCE_CACHE_MAX_ALLOCATIONS_PER_FRAME 128 // Maximum new physical bricks admitted per frame. Lower values reduce allocation spikes but fill the cache more slowly. [32 64 128 256 512]
#define RADIANCE_CACHE_RESIDENT_HYSTERESIS_BUCKETS 2 // Distance-bucket advantage for resident bricks. Higher values reduce camera-motion churn but retain old bricks longer. [0 1 2 3 4 6 8]
#define RADIANCE_CACHE_MARK_TILE_SIZE 8 // One screen sample per NxN tile submits geometry requests. Lower values improve coverage but increase request atomics. [4 8 16]
#define RADIANCE_CACHE_FIRST_REFLECTION_THRESHOLD 0.25 // Skip L2 at the first reflected hit below this primary GGX alpha when another bounce is available. [0.0 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50 0.55 0.60 0.65 0.70 0.75 0.80 0.85 0.90 0.95 1.0]
#define RADIANCE_CACHE_ROUGH_SPECULAR_THRESHOLD 0.35 // PSR-style cascaded roughness required before a secondary specular lobe may terminate into the cache. Lower values are faster; higher values preserve sharper reflections. [0.15 0.2 0.25 0.3 0.35 0.4 0.5 0.6 0.8]
#define RADIANCE_CACHE_DIFFUSE_MIN_BOUNCE 2 // First path bounce at which a diffuse lobe may terminate into the world-space L2 cache. Higher values reduce voxel artifacts but trace more rays. [2 3 4 5 6]
#define VOXEL_SIZE 1.0 // Radiance-cache voxel size in world units. Lower values increase spatial precision at the cost of memory and fill rate. [0.5 0.75 1.0 1.5 2.0]
#define RADIANCE_CACHE_FILTER_MAX_HIST 16.0 // Steady-state Kish effective sample count (N_eff) for cache temporal EMA. Higher values reduce variance; lower values react faster and ghost less. [1.0 2.0 3.0 4.0 6.0 8.0 12.0 16.0 24.0 32.0]
#define RADIANCE_CACHE_UPDATE_PERIOD 4 // Existing cache voxels update once per N frames; newly allocated bricks are fully initialized immediately. [1 2 4 8 16]

#include "/denoiser/settings.glsl"

// -- Anti-Aliasing (Post-TAA) --
#define TAA_ENABLED 1 // Post-process temporal anti-aliasing with sub-pixel camera jitter. [0 1]
#define TAA_SHARPENING 0.35 // Contrast-adaptive sharpening strength after TAA resolve. 0 disables sharpening. [0.0 0.1 0.2 0.25 0.35 0.5 0.65 0.8 1.0]

// -- Bloom --
#define CAMERA_VIGNETTE_STRENGTH 0.5 // Mix weight of the RT-projection/FOV-aware cos^4 lens falloff. 0 = off, 1 = ideal cos^4 falloff. [0.0 0.1 0.2 0.25 0.3 0.4 0.5 0.6 0.75 1.0]
#define BLOOM_MIX 0.15 // Bloom blend strength. 0 = off (scene only), 1 = full bloom. [0.0 0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.6 0.8 1.0]
#define BLOOM_DIFFUSION_SCALE 1.0 // Multiplies the physical RGB scattering sigma at every Gaussian diffusion stage. [0.5 0.625 0.75 0.875 1.0 1.125 1.25 1.5]
#define BLOOM_CHROMATIC_SCATTER 0.5 // Rayleigh fraction of lens-scattering power. 0 = wavelength-independent large-particle limit; 1 = pure small-particle Rayleigh limit. [0.0 0.125 0.25 0.375 0.5 0.625 0.75 0.875 1.0]

// -- Exposure & Display --
#define DISPLAY_MAX_LUMINANCE 100 // Peak brightness reference in nits for auto exposure. Higher values lower the target exposure. [50 75 100 150 200 300 400 500 600 700 800 900 1000]
#define DISPLAY_PAPER_WHITE_LUMINANCE 0.5 // Target sRGB brightness for the exposure meter. Higher values raise the target exposure. [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0]
#define AUTO_EXPOSURE_OUTLIER_TOLERANCE 2.0 // Log-luminance outlier weighting width. Lower values reject extreme samples more aggressively; higher values retain more of them. [0.25 0.5 0.75 1.0 1.5 2.0 3.0 4.0 6.0 8.0]
#define EXPOSURE_CURVE_K 0.0 // Shadow toe before tone mapping. Higher values deepen shadows at a fixed exposure. [0.0 0.1 0.25 0.5 1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0]
#define PUPIL_MIN_DIAMETER_MM 2.0 // Minimum physical pupil diameter in millimetres. Limits fast optical adaptation in bright scenes; neural adaptation still supplies the remaining exposure range. [1.0 1.5 2.0 2.5 3.0 3.5 4.0]
#define PUPIL_MAX_DIAMETER_MM 8.0 // Maximum physical pupil diameter in millimetres. Limits fast optical adaptation in dark scenes; neural adaptation still supplies the remaining exposure range. [4.0 5.0 6.0 7.0 8.0 9.0 10.0]

// -- Misc --
#define FIREFLY_SUPPRESSION_MULTIPLIER 50.0 // Per-sample brightness cap multiplier (× average exposure). Lower values clamp fireflies more aggressively. [1.0 5.0 10.0 25.0 50.0 100.0 250.0 500.0]
#define GI_CLAMP_MAX 32000.0 // Hard ceiling on indirect lighting before MaxEnt encoding. Prevents individual path outliers from destabilising the light field. Higher = more headroom, lower = stronger clamping. [50.0 75.0 100.0 150.0 250.0 500.0 1000.0 2500.0 5000.0 10000.0 20000.0 32000.0]
#define VPROJDIST_SKY 60000.0 // Virtual projected distance assigned to sky hits (m). Used by specular/refraction denoiser to tag infinity. [5000.0 10000.0 25000.0 50000.0 60000.0 100000.0 250000.0]

// -- Debug --
#define DEBUG_TERRAIN_DI 0 // Block-light timing tests. 1 substitutes white emitters, 2 also skips visibility. [0 1 2]
#ifndef DEBUG_RT_FORCE_GEOMETRY_NORMAL
#define DEBUG_RT_FORCE_GEOMETRY_NORMAL 0 // Use face-forward geometry normals for all RT material evaluations and bypass RT POM. Raster G-buffer materials are unchanged. [0 1]
#endif
#ifndef DEBUG_VIEW
#define DEBUG_VIEW 0 // Categorized debug output mode. IDs are declared in /lib/debug/view_ids.glsl. [0 1 2 3 4 5 6 7 10 11 12 13 20 21 22 23 24 25 26 27 28 30 31 32 33 34 35 36 37 38 39 40 41 42 43 50 51 52 53 54 55 60 61 62 70 71]
#endif

/*
const int colortex0Format = RGBA32F;
const int colortex3Format = RGBA32UI;
const int colortex4Format = RGBA32UI;
const int colortex5Format = RGBA32UI;
const int colortex6Format = RGBA32UI;
const int colortex7Format = RGBA32F;
const int colortex8Format = RGBA32F;

const bool colortex3Clear = true;
const bool colortex4Clear = true;
const bool colortex5Clear = true;
const bool colortex6Clear = true;
const bool colortex7Clear = true;
const bool colortex8Clear = true;
*/

#endif // SETTINGS_GLSL
