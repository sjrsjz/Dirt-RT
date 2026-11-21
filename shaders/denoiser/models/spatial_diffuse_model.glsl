// Center-Neff diffuse spatial model. SHA-256: 4d61437f80103131423433dbf35624771bf808df46676e773621122e7e92dc64
void momentFilterTaps(inout MomentSpatialSum sum, MomentState center,
        vec2 variance, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_LEVEL == 1
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.2115868926, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(0.6612542272, 0.7508842945);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1103242636, vec2(0.1713254303, 0.130003944), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1103242636, vec2(0.1713254303, 0.130003944), 0.0, false);
    }
    {
        const vec2 v = vec2(-0.2318608016, 1.489938974);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1087595597, vec2(0.1829966009, 0.1369681209), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1087595597, vec2(0.1829966009, 0.1369681209), 0.0, false);
    }
    {
        const vec2 v = vec2(2.487241745, 2.306480408);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.06963183731, vec2(0.06351752579, 0.05741393939), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.06963183731, vec2(0.06351752579, 0.05741393939), 0.0, false);
    }
    {
        const vec2 v = vec2(-1.499211311, 1.461130381);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1054908708, vec2(0.06017762795, 0.05419452116), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1054908708, vec2(0.06017762795, 0.05419452116), 0.0, false);
    }
#elif MOMENT_LEVEL == 2
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.2050522864, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(2.427804708, -0.4522338808);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1240404025, vec2(0.06641682237, 0.06140100956), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1240404025, vec2(0.06641682237, 0.06140100956), 0.0, false);
    }
    {
        const vec2 v = vec2(-0.4947221875, 1.415317059);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1346361935, vec2(0.06518151611, 0.05987398699), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1346361935, vec2(0.06518151611, 0.05987398699), 0.0, false);
    }
    {
        const vec2 v = vec2(2.493069649, 1.501719952);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.06821999699, vec2(0.03830720112, 0.0349820964), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.06821999699, vec2(0.03830720112, 0.0349820964), 0.0, false);
    }
    {
        const vec2 v = vec2(-1.500333905, 2.361596346);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.07057727128, vec2(0.03566225246, 0.03252604976), 0.0, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.07057727128, vec2(0.03566225246, 0.03252604976), 0.0, false);
    }
#elif MOMENT_LEVEL == 3
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.2237472087, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(3.469196081, 0.5005967617);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1000755057, vec2(0.05959395319, 0.05098083615), 0.6451967955, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1000755057, vec2(0.05959395319, 0.05098083615), 0.6451967955, false);
    }
    {
        const vec2 v = vec2(-0.3275724351, 4.491641045);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1018218398, vec2(0.06162648648, 0.05319036916), 0.5063330531, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1018218398, vec2(0.06162648648, 0.05319036916), 0.5063330531, false);
    }
    {
        const vec2 v = vec2(3.501217127, 4.517352581);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.0853369534, vec2(0.09055064619, 0.07640329748), 0.1312316358, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.0853369534, vec2(0.09055064619, 0.07640329748), 0.1312316358, false);
    }
    {
        const vec2 v = vec2(-4.503880024, 3.524691105);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1008920595, vec2(0.09099371731, 0.07638736069), 0.08153318614, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1008920595, vec2(0.09099371731, 0.07638736069), 0.08153318614, false);
    }
#elif MOMENT_LEVEL == 4
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.002980196383, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(2.914353848, -0.8173129559);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.08753541857, vec2(0.6119380593, 0.5436201692), 0.01652295887, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.08753541857, vec2(0.6119380593, 0.5436201692), 0.01652295887, false);
    }
    {
        const vec2 v = vec2(-2.014998674, 7.210206032);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1030000523, vec2(0.5094425678, 0.4212445915), 0.06009599939, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1030000523, vec2(0.5094425678, 0.4212445915), 0.06009599939, false);
    }
    {
        const vec2 v = vec2(-5.203965664, -8.395648956);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1464096308, vec2(0.3769144118, 0.3033362925), 0.07490126044, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1464096308, vec2(0.3769144118, 0.3033362925), 0.07490126044, false);
    }
    {
        const vec2 v = vec2(11.25768757, -5.496582031);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1615647972, vec2(0.2712723017, 0.2117839009), 0.1843668073, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1615647972, vec2(0.2712723017, 0.2117839009), 0.1843668073, false);
    }
#elif MOMENT_LEVEL == 5
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.03938013688, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(6.264847755, 0.7682811022);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.0853259787, vec2(0.2714546025, 0.2544413805), 0.5361482501, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.0853259787, vec2(0.2714546025, 0.2544413805), 0.5361482501, false);
    }
    {
        const vec2 v = vec2(-2.485530376, 14.22783279);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1033953726, vec2(0.306945622, 0.2791137993), 0.501727581, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1033953726, vec2(0.306945622, 0.2791137993), 0.501727581, false);
    }
    {
        const vec2 v = vec2(-12.88310719, -18.57370949);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1456664801, vec2(0.366147548, 0.3288321793), 0.449112922, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1456664801, vec2(0.366147548, 0.3288321793), 0.449112922, false);
    }
    {
        const vec2 v = vec2(20.65607071, -9.090610504);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1459220648, vec2(0.3752979636, 0.3321047127), 0.4403166175, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1459220648, vec2(0.3752979636, 0.3321047127), 0.4403166175, false);
    }
#elif MOMENT_LEVEL == 6
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size,
        0.07502280176, vec2(0.0), 1.0, true);
    {
        const vec2 v = vec2(18.39312172, 0.8450253606);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.06796093285, vec2(0.3497070372, 0.3436663449), 0.3925629556, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.06796093285, vec2(0.3497070372, 0.3436663449), 0.3925629556, false);
    }
    {
        const vec2 v = vec2(-9.348515511, 33.90821457);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1192618832, vec2(0.3700743318, 0.365023464), 0.4448337853, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1192618832, vec2(0.3700743318, 0.365023464), 0.4448337853, false);
    }
    {
        const vec2 v = vec2(-26.7320919, -41.90072632);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1389552802, vec2(0.3914837539, 0.3833254576), 0.4327865839, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1389552802, vec2(0.3914837539, 0.3833254576), 0.4327865839, false);
    }
    {
        const vec2 v = vec2(42.68438721, -16.61539459);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, variance, guide, p, offset, size,
            0.1363104731, vec2(0.3839365244, 0.376598686), 0.4292543828, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size,
            0.1363104731, vec2(0.3839365244, 0.376598686), 0.4292543828, false);
    }
#endif
}
