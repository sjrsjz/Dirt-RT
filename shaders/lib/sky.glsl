#ifndef SKY_GLSL
#define SKY_GLSL
#include "/lib/constants.glsl"
#include "/lib/buffers/frame_data.glsl"
#include "/lib/common.glsl"
#ifdef ATMOSPHERE_LUT
#include "/lib/atmosphere/integrate.glsl"
bool useAtmosphereLut = false;
#endif
#if END_SKYBOX == 1
#include "/lib/end_sky.glsl"
#endif

int skyWorldType = WORLD_OVERWORLD;
float S_R = 0.0;
float cosD_S = 0.0;
float b_k = 0.0; // mix

vec3 Mie = vec3(0.0);
vec3 Rayleigh = vec3(0.0);
vec3 b_k0 = vec3(0.0);
vec3 b_Q = vec3(0.0); // absorption
vec3 b_g0 = vec3(0.0); // single scatter

const float P = 30000.;
const float R = 6370000;
// Clear-sky reference: sea level, low aerosol loading, spring equinox at
// 30 degrees north (30 degree solar zenith at local noon). With the default
// atmosphere below this integrates to approximately 900 W/m^2 DNI,
// 70 W/m^2 DHI and 850 W/m^2 GHI at the reference sun elevation.
const vec3 Sun = vec3(SKY_SUN_IRRADIANCE);
const vec3 Moon = vec3(SKY_MOON_IRRADIANCE);
float celestial_strength = 0.0;

void setSkyVars(int worldType) {
    skyWorldType = worldType;
#ifdef ATMOSPHERE_LUT
    useAtmosphereLut = worldType == WORLD_OVERWORLD && atmosphereLuts.ready == ATMOSPHERE_READY;
    if (useAtmosphereLut) {
        S_R = EARTH_SUN_ANGULAR_RADIUS_TAN;
    } else
#endif
    {
        switch (worldType) {
        case WORLD_THE_END:
            S_R = 0.25;
            Rayleigh = vec3(5.8e-6, 1.35e-5, 3.31e-5);
            Mie = vec3(luma(Rayleigh));
            b_k = 0.9;
            break;
        case WORLD_THE_NETHER:
            S_R = 0.05;
            Rayleigh = 100.0 * vec3(5.8e-6, 1.35e-4, 1.35e-4);
            Mie = vec3(luma(Rayleigh));
            b_k = 0.5;
            break;
        default:
            S_R = EARTH_SUN_ANGULAR_RADIUS_TAN;
            Rayleigh = vec3(5.8e-6, 1.35e-5, 3.31e-5);
            Mie = vec3(luma(Rayleigh));
            b_k = 0.1 + rainStrength_global * 0.9;
            break;
        }
        b_k0 = mix(Rayleigh, Mie, b_k);
        b_Q = b_k0 / P; // absorption
        b_g0 = b_k0; // single scatter
    }
    cosD_S = 1.0 / sqrt(1.0 + S_R * S_R);
    celestial_strength = 4.0 / (5.0 * PI * max(1e-6, 1.0 - cosD_S));
}

vec3 skySunDirection() {
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) return atmosphereLuts.sunDirection;
#endif
    return lightDir_global;
}

float distance_to_surface(float R, float y, float A) {
    return max(sqrt(R * R - y * y * (1.0 - A * A)) - y * A, 0.0);
}

vec3 skyDiscTransmittance(float pos_y, float zenithCosine) {
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) return sampleAtmosphereTransmittance(atmosphereAltitude(pos_y), zenithCosine);
#endif
    vec3 t = b_Q * 0.5 * (P - pos_y);
    return exp(-t * distance_to_surface(P + R, R + pos_y, zenithCosine));
}

vec3 skyAnalyticPhase(float cosTheta, vec3 g2) {
    vec3 tmp = 1.0 + g2 - 2.0 * b_g0 * cosTheta;
    tmp *= tmp * tmp;
    return (3.0 / (8.0 * PI)) * (1.0 + cosTheta * cosTheta)
        * (1.0 - g2) / (2.0 + g2) * inversesqrt(max(tmp, vec3(1e-20)));
}

vec3 skyAnalyticOpticalFactor(vec3 t, float rTop, float y, float nY,
        float nDist, float dY, float dDist) {
    float dy = nY - dY;
    if (abs(dy) > 1e-4) {
        return abs((exp(-t * nDist) - exp(-t * dDist)) / dy);
    }
    // Exact L'Hopital limit as nY -> dY so elevation-matched rays stay finite.
    float radical = sqrt(max(rTop * rTop - y * y * (1.0 - nY * nY), 1e-6));
    return t * exp(-t * nDist) * ((y * nDist) / radical);
}

vec3 sampleAnalyticSky(float pos_y, vec3 n, vec3 lightDir, bool includeDiscs) {
    vec3 moonDir = -lightDir;
    vec3 g2 = b_g0 * b_g0;
    float dotNL = dot(n, lightDir);
    vec3 g_sun = skyAnalyticPhase(dotNL, g2);
    vec3 g_moon = skyAnalyticPhase(-dotNL, g2);

    vec3 t = b_Q * 0.5 * (P - pos_y);
    float rTop = P + R;
    float y = R + pos_y;
    float n_distance = distance_to_surface(rTop, y, n.y);
    float s_distance = distance_to_surface(rTop, y, lightDir.y);
    float m_distance = distance_to_surface(rTop, y, moonDir.y);

    vec3 sun_normal = normalize(vec3(0.0, y, 0.0) - lightDir * s_distance);
    vec3 moon_normal = normalize(vec3(0.0, y, 0.0) - moonDir * m_distance);

    vec3 c_sun = Sun * g_sun
        * skyAnalyticOpticalFactor(t, rTop, y, n.y, n_distance, lightDir.y, s_distance)
        * max(dot(lightDir, sun_normal), 0.0);
    vec3 c_moon = Moon * g_moon
        * skyAnalyticOpticalFactor(t, rTop, y, n.y, n_distance, moonDir.y, m_distance)
        * max(dot(moonDir, moon_normal), 0.0);

    if (includeDiscs) {
        float disc_core = 1.0 - (1.0 - cosD_S) * 0.25;
        vec3 transmittance = celestial_strength * exp(-t * n_distance);
        c_sun += Sun * transmittance * smoothstep(cosD_S, disc_core, dotNL);
        c_moon += Moon * transmittance * smoothstep(cosD_S, disc_core, -dotNL);
    }

    return max(c_sun + c_moon, 0.0);
}

// Background radiance, including the solar and lunar discs.
vec3 sampleSky(float pos_y, in vec3 n, in vec3 lightDir) {
    #if END_SKYBOX == 1
    if (skyWorldType == WORLD_THE_END) return sampleEndSky(n);
    #endif
    lightDir = -normalize(lightDir);
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) {
        float discCore = 1.0 - (1.0 - cosD_S) * 0.25;
        float lightCosine = dot(n, lightDir);
        vec3 discs = Sun * smoothstep(cosD_S, discCore, lightCosine)
            + Moon * smoothstep(cosD_S, discCore, -lightCosine);
        vec3 sky = sampleAtmosphereSky(pos_y, n);
        if (discs.r > 0.0) sky += celestial_strength * skyDiscTransmittance(pos_y, n.y) * discs;
        return sky;
    }
#endif
    return sampleAnalyticSky(pos_y, n, lightDir, true);
}

// Solar-disc radiance only. The path tracer treats this finite cone as an
// explicit light and applies MIS against BSDF sampling. Keeping it separate
// from atmospheric scattering makes sampleSkyNoSun() + NEE an exact partition
// instead of integrating the sky background inside the solar cone twice.
vec3 sampleSkySunDisc(float pos_y, in vec3 n, in vec3 lightDir) {
    #if END_SKYBOX == 1
    if (skyWorldType == WORLD_THE_END) return vec3(0.0);
    #endif

    lightDir = -normalize(lightDir);
    float disc_core = 1.0 - (1.0 - cosD_S) * 0.25;
    float coverage = smoothstep(cosD_S, disc_core, dot(n, lightDir));
    if (coverage <= 0.0) return vec3(0.0);
    vec3 disc = celestial_strength * skyDiscTransmittance(pos_y, n.y) * coverage;
    return max(Sun * disc, vec3(0.0));
}

// Pixel-footprint-filtered solar disc for raster composition. The path tracer
// must keep using the unfiltered radiance/PDF above; this function only turns
// the point evaluation performed for a display pixel into an area estimate.
// The expensive grid is evaluated only for pixels whose footprint intersects
// the soft solar-disc boundary.
vec3 sampleSkySunDiscFiltered(
    float pos_y,
    in vec3 n,
    in vec3 lightDir,
    in vec3 rayDx,
    in vec3 rayDy
) {
    #if END_SKYBOX == 1
    if (skyWorldType == WORLD_THE_END) return vec3(0.0);
    #endif

    lightDir = -normalize(lightDir);
    n = normalize(n);
    float disc_core = 1.0 - (1.0 - cosD_S) * 0.25;
    float centreDot = dot(n, lightDir);
    float dotRadius = 0.5 * (
        abs(dot(rayDx, lightDir)) + abs(dot(rayDy, lightDir))) + 2e-7;
    float horizon = -2.0;
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) horizon = atmosphereHorizon(atmosphereAltitude(pos_y));
#endif
    float verticalRadius = 0.5 * (abs(rayDx.y) + abs(rayDy.y));
    if (centreDot + dotRadius <= cosD_S || n.y + verticalRadius < horizon) return vec3(0.0);

    float coverage;
    if (centreDot - dotRadius >= disc_core && n.y - verticalRadius >= horizon) {
        coverage = 1.0;
    } else {
        coverage = 0.0;
        const int DISC_GRID = 8;
        for (int sy = 0; sy < DISC_GRID; ++sy) {
            for (int sx = 0; sx < DISC_GRID; ++sx) {
                vec2 o = (vec2(sx, sy) + 0.5) / float(DISC_GRID) - 0.5;
                vec3 sampleDirection = normalize(n + rayDx * o.x + rayDy * o.y);
                coverage += step(horizon, sampleDirection.y)
                    * smoothstep(cosD_S, disc_core, dot(sampleDirection, lightDir));
            }
        }
        coverage *= 1.0 / float(DISC_GRID * DISC_GRID);
    }

    vec3 transmittance = skyDiscTransmittance(pos_y, max(n.y, horizon));
    return max(Sun * celestial_strength * transmittance * coverage, vec3(0.0));
}

// 无日盘天空 — PT pass 非 NEE 光线天空命中用
vec3 sampleSkyNoSun(float pos_y, in vec3 n, in vec3 lightDir) {
    #if END_SKYBOX == 1
    if (skyWorldType == WORLD_THE_END) return sampleEndSky(n);
    #endif
#ifdef ATMOSPHERE_LUT
    if (useAtmosphereLut) return sampleAtmosphereSky(pos_y, n);
#endif
    return sampleAnalyticSky(pos_y, n, -normalize(lightDir), false);
}

#endif // SKY_GLSL
