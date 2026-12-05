// Full-resolution rank-one model and refitted exp(-x^2) variance gate.
// Each tap pair stores mass, luma coefficient, direction coefficient and factor loading.
// l1.json SHA-256: b46d1e048641fa34240c5c826d9c4f1f07046d365200272b008d9f6a4f428a5e
// variance-gate.json SHA-256: 583045a43c0bc4a34f7dcb599ea46f22415dd32a38a595090d8532d6f63a5fd0
const float momentSpatialPrior = 0.987630785;

#if MOMENT_LEVEL == 1
const float momentSpatialKernelVariance = 0.961827419;
const vec3 momentSpatialVarianceFit = vec3(127.749755, 1.0001874, 0.702805519);
#elif MOMENT_LEVEL == 2
const float momentSpatialKernelVariance = 1.54479573;
const vec3 momentSpatialVarianceFit = vec3(978.557129, -0.477747977, 2.56269956);
#elif MOMENT_LEVEL == 3
const float momentSpatialKernelVariance = 10.8177619;
const vec3 momentSpatialVarianceFit = vec3(6897.87688, -0.433906734, -8.72575474);
#elif MOMENT_LEVEL == 4
const float momentSpatialKernelVariance = 44.8419627;
const vec3 momentSpatialVarianceFit = vec3(17676.8321, -0.735569239, -5.79407978);
#elif MOMENT_LEVEL == 5
const float momentSpatialKernelVariance = 169.631583;
const vec3 momentSpatialVarianceFit = vec3(99775.6085, -0.334454745, -4.96637344);
#elif MOMENT_LEVEL == 6
const float momentSpatialKernelVariance = 769.440547;
const vec3 momentSpatialVarianceFit = vec3(272830.691, -0.208733812, -4.16353464);
#endif

// The validated center has zero rejection distance and already lives in registers.
void momentFilterTaps(inout MomentSpatialSum sum, MomentState center,
        vec2 centerPopulation, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_LEVEL == 1
    const float centerMass = 0.213717759;
    const vec4 pair0 = vec4(0.121113189, 0.236285076, 0.171281934, 0.0);
    const vec4 pair1 = vec4(0.129611418, 0.290779054, 0.198981106, 0.0);
    const vec4 pair2 = vec4(0.0508594327, 0.144351706, 0.140792206, 0.0);
    const vec4 pair3 = vec4(0.0915570781, 0.15098235, 0.158108234, 0.0);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(0.661254227, 0.750884295);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-0.231860802, 1.48993897);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(2.48724174, 2.30648041);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(-1.49921131, 1.46113038);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#elif MOMENT_LEVEL == 2
    const float centerMass = 0.230247542;
    const vec4 pair0 = vec4(0.138056666, 0.116965763, 0.105767034, 0.0);
    const vec4 pair1 = vec4(0.140283912, 0.0889493674, 0.0815402046, 0.0);
    const vec4 pair2 = vec4(0.0509745404, 0.0408017896, 0.038740404, 0.0);
    const vec4 pair3 = vec4(0.0555610992, 0.0601019673, 0.0578315072, 5.43081387e-06);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(2.42780471, -0.452233881);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-0.494722188, 1.41531706);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(2.49306965, 1.50171995);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(-1.50033391, 2.36159635);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#elif MOMENT_LEVEL == 3
    const float centerMass = 0.214343384;
    const vec4 pair0 = vec4(0.0861675441, 0.302119732, 0.091801323, 0.751641452);
    const vec4 pair1 = vec4(0.10468021, 0.188340113, 0.0661164001, 0.567903817);
    const vec4 pair2 = vec4(0.0887033269, 0.146733418, 0.0699230507, 0.317525268);
    const vec4 pair3 = vec4(0.113277249, 0.0943553895, 0.054823149, 0.246866688);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(3.46919608, 0.500596762);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-0.327572435, 4.49164104);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(3.50121713, 4.51735258);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(-4.50388002, 3.5246911);
        ivec2 offset = ivec2(roundEven(v));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#elif MOMENT_LEVEL == 4
    const float centerMass = 0.00359998201;
    const vec4 pair0 = vec4(0.088796556, 1.48839378, 0.284466028, 0.133678168);
    const vec4 pair1 = vec4(0.109315038, 0.272960395, 0.178252533, 0.207430795);
    const vec4 pair2 = vec4(0.150900885, 0.331550062, 0.501522124, 0.226433799);
    const vec4 pair3 = vec4(0.14918755, 0.284500301, 0.191631079, 0.31740129);
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(2.91435385, -0.817312956);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-2.01499867, 7.21020603);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(-5.20396566, -8.39564896);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(11.2576876, -5.49658203);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#elif MOMENT_LEVEL == 5
    const float centerMass = 0.0468649007;
    const vec4 pair0 = vec4(0.0878223926, 0.260012746, 0.130839616, 0.552764952);
    const vec4 pair1 = vec4(0.105848357, 0.361884147, 0.257026523, 0.524377465);
    const vec4 pair2 = vec4(0.140721217, 0.34173131, 0.214311406, 0.49019444);
    const vec4 pair3 = vec4(0.142175585, 0.370429933, 0.34266451, 0.469557881);
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(6.26484776, 0.768281102);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-2.48553038, 14.2278328);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(-12.8831072, -18.5737095);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(20.6560707, -9.0906105);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#elif MOMENT_LEVEL == 6
    const float centerMass = 0.0905014426;
    const vec4 pair0 = vec4(0.07628984, 0.458909452, 0.258984238, 0.303721219);
    const vec4 pair1 = vec4(0.11718519, 0.529255271, 0.351437181, 0.315018892);
    const vec4 pair2 = vec4(0.13243103, 0.58475697, 0.36256367, 0.296601355);
    const vec4 pair3 = vec4(0.128843263, 0.539820671, 0.353446215, 0.27799803);
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentAccumulateSpatialTap(sum, center, 0.0, centerMass, 1.0);
    {
        const vec2 v = vec2(18.3931217, 0.845025361);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair0.x, pair0.yz, pair0.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair0.x, pair0.yz, pair0.w, false);
    }
    {
        const vec2 v = vec2(-9.34851551, 33.9082146);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair1.x, pair1.yz, pair1.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair1.x, pair1.yz, pair1.w, false);
    }
    {
        const vec2 v = vec2(-26.7320919, -41.9007263);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair2.x, pair2.yz, pair2.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair2.x, pair2.yz, pair2.w, false);
    }
    {
        const vec2 v = vec2(42.6843872, -16.6153946);
        ivec2 offset = ivec2(roundEven(vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y)));
        momentSpatialTap(sum, center, centerPopulation, guide, p, offset, size,
            pair3.x, pair3.yz, pair3.w, false);
        momentSpatialTap(sum, center, centerPopulation, guide, p, -offset, size,
            pair3.x, pair3.yz, pair3.w, false);
    }
#endif
}
