// Random-start full-resolution rank-one kernel with inverse-q tap weights.
// Model SHA-256: 63faba5c9aa0d2e65d82d72068c925a5b3184613e607ead148ea38075949b42c
const float momentSpatialPrior = 0.545782268;

#if MOMENT_LEVEL == 1
const float momentSpatialCenterVarianceScale = 0.878216505;
const float momentSpatialTapVarianceScale = 1.12178349;
#elif MOMENT_LEVEL == 2
const float momentSpatialCenterVarianceScale = 0.884106755;
const float momentSpatialTapVarianceScale = 1.11589324;
#elif MOMENT_LEVEL == 3
const float momentSpatialCenterVarianceScale = 1.25326139;
const float momentSpatialTapVarianceScale = 0.746738613;
#elif MOMENT_LEVEL == 4
const float momentSpatialCenterVarianceScale = 0.997061729;
const float momentSpatialTapVarianceScale = 1.00293827;
#elif MOMENT_LEVEL == 5
const float momentSpatialCenterVarianceScale = 1.38683271;
const float momentSpatialTapVarianceScale = 0.613167286;
#elif MOMENT_LEVEL == 6
const float momentSpatialCenterVarianceScale = 0.934371114;
const float momentSpatialTapVarianceScale = 1.06562889;
#endif

#if MOMENT_LEVEL == 1
const float momentSpatialKernelVariance = 2.95062025;
#elif MOMENT_LEVEL == 2
const float momentSpatialKernelVariance = 4.72652974;
#elif MOMENT_LEVEL == 3
const float momentSpatialKernelVariance = 8.64977025;
#elif MOMENT_LEVEL == 4
const float momentSpatialKernelVariance = 52.3754064;
#elif MOMENT_LEVEL == 5
const float momentSpatialKernelVariance = 184.362607;
#elif MOMENT_LEVEL == 6
const float momentSpatialKernelVariance = 603.080035;
#endif

// The decoded center has zero rejection distance and unit relative confidence.
void momentFilterTaps(inout MomentSpatialSum sum, MomentState center,
        vec2 centerPopulation, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_LEVEL == 1
    momentAccumulateSpatialTap(sum, center, 0.0, 0.191303238, 0.0, 1.0);
    {
        const ivec2 offset = ivec2(2, 3);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0943995416, vec2(0.463755518, 0.12976779), 0.734562933, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0943995416, vec2(0.463755518, 0.12976779), 0.734562933, false);
    }
    {
        const ivec2 offset = ivec2(1, 1);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.147983715, vec2(0.485531926, 0.273938835), 0.964815974, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.147983715, vec2(0.485531926, 0.273938835), 0.964815974, false);
    }
    {
        const ivec2 offset = ivec2(-2, 0);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0753430873, vec2(0.367137343, 0.107626997), 0.173754513, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0753430873, vec2(0.367137343, 0.107626997), 0.173754513, false);
    }
    {
        const ivec2 offset = ivec2(3, -2);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0866220295, vec2(0.0572992377, 0.393027604), 0.408698738, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0866220295, vec2(0.0572992377, 0.393027604), 0.408698738, false);
    }
#elif MOMENT_LEVEL == 2
    momentAccumulateSpatialTap(sum, center, 0.0, 0.141023338, 0.0, 1.0);
    {
        const ivec2 offset = ivec2(4, 0);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.119852476, vec2(0.443480134, 0.139516428), 0.11752174, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.119852476, vec2(0.443480134, 0.139516428), 0.11752174, false);
    }
    {
        const ivec2 offset = ivec2(-1, 0);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0511441007, vec2(0.232548341, 0.250023514), 0.407482266, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0511441007, vec2(0.232548341, 0.250023514), 0.407482266, false);
    }
    {
        const ivec2 offset = ivec2(0, 3);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.150661677, vec2(0.3880983, 0.246454373), 0.220003903, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.150661677, vec2(0.3880983, 0.246454373), 0.220003903, false);
    }
    {
        const ivec2 offset = ivec2(2, 3);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.107830055, vec2(0.601220071, 0.249741629), 0.610705435, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.107830055, vec2(0.601220071, 0.249741629), 0.610705435, false);
    }
#elif MOMENT_LEVEL == 3
    momentAccumulateSpatialTap(sum, center, 0.0, 0.039276816, 0.135882482, 1.0);
    {
        const ivec2 offset = ivec2(-5, 1);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.110319696, vec2(0.332764417, 0.598250926), 0.427462548, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.110319696, vec2(0.332764417, 0.598250926), 0.427462548, false);
    }
    {
        const ivec2 offset = ivec2(1, 3);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.129332721, vec2(0.719266772, 0.263018698), 0.630168557, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.129332721, vec2(0.719266772, 0.263018698), 0.630168557, false);
    }
    {
        const ivec2 offset = ivec2(0, -1);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.111999422, vec2(0.166080892, 0.712742925), 0.548039138, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.111999422, vec2(0.166080892, 0.712742925), 0.548039138, false);
    }
    {
        const ivec2 offset = ivec2(5, -3);
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.128709748, vec2(0.598358929, 0.345732957), 0.508619428, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.128709748, vec2(0.598358929, 0.345732957), 0.508619428, false);
    }
#elif MOMENT_LEVEL == 4
    // Share only the rotating L4/L5 angles within each 2x2 block. Keep the
    // static L6 angle per pixel to avoid a persistent grid in the response.
    uint code = texelFetch(momentFilterTable, (p >> 1) & 255, 0).x;
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, 0.0452191234, 0.271732539, 1.0);
    {
        const vec2 v = vec2(-5.84359169, 4.1148572);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0941424668, vec2(0.416686356, 0.453092396), 0.511338592, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0941424668, vec2(0.416686356, 0.453092396), 0.511338592, false);
    }
    {
        const vec2 v = vec2(10.1432581, -0.662511468);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.135885715, vec2(0.224116907, 0.783802032), 0.38029176, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.135885715, vec2(0.224116907, 0.783802032), 0.38029176, false);
    }
    {
        const vec2 v = vec2(-2.9612, -7.84342003);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.110897675, vec2(0.51492095, 0.479044497), 0.666251957, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.110897675, vec2(0.51492095, 0.479044497), 0.666251957, false);
    }
    {
        const vec2 v = vec2(-2.81571174, 13.4446707);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.136464566, vec2(0.636330545, 0.349677294), 0.633661389, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.136464566, vec2(0.636330545, 0.349677294), 0.633661389, false);
    }
#elif MOMENT_LEVEL == 5
    uint code = texelFetch(momentFilterTable, (p >> 1) & 255, 0).y;
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, 0.0249954518, 0.549800217, 1.0);
    {
        const vec2 v = vec2(-0.610645354, 1.10654175);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.114715688, vec2(0.536559165, 0.548921525), 0.315539747, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.114715688, vec2(0.536559165, 0.548921525), 0.315539747, false);
    }
    {
        const vec2 v = vec2(-3.62122488, -25.4678974);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.125805646, vec2(0.67270422, 0.59094131), 0.64341861, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.125805646, vec2(0.67270422, 0.59094131), 0.64341861, false);
    }
    {
        const vec2 v = vec2(-20.3722305, 19.6187801);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.111694738, vec2(0.128495753, 0.821238935), 0.333539903, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.111694738, vec2(0.128495753, 0.821238935), 0.333539903, false);
    }
    {
        const vec2 v = vec2(8.67821789, -3.20206165);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.135286212, vec2(0.478554487, 0.727005482), 0.491740882, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.135286212, vec2(0.478554487, 0.727005482), 0.491740882, false);
    }
#elif MOMENT_LEVEL == 6
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, 0.18943195, 0.0, 1.0);
    {
        const vec2 v = vec2(-44.1701546, 2.26365113);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.100849256, vec2(0.457508862, 0.438211471), 0.159579158, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.100849256, vec2(0.457508862, 0.438211471), 0.159579158, false);
    }
    {
        const vec2 v = vec2(4.83489323, 26.0720177);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.102279916, vec2(0.556775331, 0.388297766), 0.0, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.102279916, vec2(0.556775331, 0.388297766), 0.0, false);
    }
    {
        const vec2 v = vec2(25.3389435, 7.20399284);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.0989410505, vec2(0.565356672, 0.222674683), 0.0, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.0989410505, vec2(0.565356672, 0.222674683), 0.0, false);
    }
    {
        const vec2 v = vec2(14.0249271, -48.7704811);
        ivec2 offset = ivec2(roundEven(vec2(cs*v.x-sn*v.y, sn*v.x+cs*v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            0.10321378, vec2(0.583214641, 0.327103794), 0.0, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            0.10321378, vec2(0.583214641, 0.327103794), 0.0, false);
    }
#endif
}
