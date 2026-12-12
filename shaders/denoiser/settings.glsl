// -- Moment denoiser --
#define MOMENT_HISTORY_CAP 4096 // Raw temporal precision cap for weighting. [1 2 4 8 16 32 64 128 256 1024 2048 4096]
#define MOMENT_FAST_RESPONSE // Detect lighting changes on a 4x4 grid for both channels.
#define MOMENT_DIFFUSE_LAMBDA 0.001 // Variance-normalized diffuse response. [0.0 0.00005 0.0001 0.00025 0.0005 0.001 0.0025 0.005 0.01 0.025 0.1]
#define MOMENT_SPECULAR_LAMBDA 0.001 // Variance-normalized reflection response at all roughnesses. [0.0 0.00005 0.0001 0.00025 0.0005 0.001 0.0025 0.005 0.01 0.025 0.1 1.0 2.0]
#define MOMENT_SPECULAR_PROBE_MODE 1 // 0 filters the probe pair. 1 filters current probes and compares with the aggregated history. [0 1]
#define MOMENT_ROUGHNESS_GATE 4.0 // Specular spatial compatibility and temporal material roughness retention. [0.0 0.25 0.5 1.0 2.0 4.0 8.0]
#define MOMENT_SPECULAR_DIRECTION_SCALE 4.0 // Scale of the specular spatial direction rejection. [0.0 0.001 0.01 0.05 0.1 0.25 0.5 0.75 1.0 1.5 2.0 4.0 8.0]

// -- MaxEnt diffuse temporal accumulation --
#define MAXENT_DIFFUSE_TEMPORAL_DEPTH_SCALE 1.0 // Reprojection footprint depth tolerance. [0.25 0.5 0.75 1.0 1.5 2.0 3.0 4.0]
#define MAXENT_DIFFUSE_TEMPORAL_REPROJECTION_RADIUS 1.0 // Diffuse reprojection footprint radius in pixels. [0.5 1.0 1.5 2.0 3.0]

// -- MaxEnt specular temporal accumulation --
// The G-buffer stores GGX alpha; the front end converts it to perceptual
// roughness exactly once before these controls are evaluated.
#define MAXENT_SPECULAR_TEMPORAL_VIRTUAL_REJECTION 0 // Apply virtual hit and coverage checks during specular reprojection. [0 1]
#define MAXENT_SPECULAR_TEMPORAL_DISOCCLUSION_THRESHOLD 0.01 // Relative temporal plane threshold. [0.0025 0.005 0.0075 0.01 0.015 0.02 0.03 0.05]
#define MAXENT_SPECULAR_TEMPORAL_LOBE_FRACTION 0.5 // Accepted GGX lobe fraction. [0.25 0.35 0.5 0.65 0.75 0.9]
#define MAXENT_SPECULAR_TEMPORAL_REPROJECTION_RADIUS 1.0 // Specular reprojection footprint radius in pixels. [0.5 1.0 1.5 2.0 3.0]
