#ifndef DIRT_MOMENT_REPROJECTION_CONFIDENCE_GLSL
#define DIRT_MOMENT_REPROJECTION_CONFIDENCE_GLSL

// Area in history pixels per current pixel. Magnification reuses fewer
// independent samples per pixel. Minification earns no additional samples
// because reprojection still reads the same four donors.
float momentHistoryQScale(float area, vec2 historySize) {
    // Differencing projected pixel coordinates incurs viewport-scale roundoff.
    float rounding = (4.0 * 1.192092896e-7) * max(historySize.x, historySize.y);
    if (isnan(area) || isinf(area) || area >= 1.0 - rounding) return 1.0;
    return inversesqrt(max(area, 1e-6));
}

#endif
