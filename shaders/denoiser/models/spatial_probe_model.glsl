// Trained on the geometry-weighted 4x4 probe input. Offsets are in probe texels.
// Model SHA-256: 01a787eb67e29c3ed9341247bb0d8ecf64d9eb4f84e07a7b84f801b9dadc6c69
const float momentSpatialPrior = 0.808021486;

#ifdef MOMENT_PAIRED_PROBE
#define MOMENT_PROBE_SUM MomentProbePairSum
#define MOMENT_PROBE_CENTER MomentProbePair
#define MOMENT_PROBE_POPULATION mat2
#define MOMENT_PROBE_WEIGHT vec2
#else
#define MOMENT_PROBE_SUM MomentSpatialSum
#define MOMENT_PROBE_CENTER MomentState
#define MOMENT_PROBE_POPULATION vec2
#define MOMENT_PROBE_WEIGHT float
#endif

void momentFilterTaps(inout MOMENT_PROBE_SUM sum, MOMENT_PROBE_CENTER center,
        MOMENT_PROBE_POPULATION centerPopulation, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_LEVEL == 1
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.387370527, vec2(0.0), 1.0, true);
    const ivec2 o1 = ivec2(1, 0);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.119942091, vec2(0.155519128, 0.12156067), 0.149366826, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.119942091, vec2(0.155519128, 0.12156067), 0.149366826, false);
    const ivec2 o2 = ivec2(0, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.119638637, vec2(0.169218823, 0.125090778), 0.146902934, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.119638637, vec2(0.169218823, 0.125090778), 0.146902934, false);
    const ivec2 o3 = ivec2(1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.0322190002, vec2(0.0640805662, 0.0547378175), 0.101167485, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.0322190002, vec2(0.0640805662, 0.0547378175), 0.101167485, false);
    const ivec2 o4 = ivec2(-1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.0345149934, vec2(0.0638503283, 0.0559960864), 0.100359604, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.0345149934, vec2(0.0638503283, 0.0559960864), 0.100359604, false);
#elif MOMENT_LEVEL == 2
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.423237592, vec2(0.0), 1.0, true);
    const ivec2 o1 = ivec2(1, 0);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.103104696, vec2(0.0497668572, 0.0458069518), 0.108037867, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.103104696, vec2(0.0497668572, 0.0458069518), 0.108037867, false);
    const ivec2 o2 = ivec2(0, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.100608945, vec2(0.0526420474, 0.047565531), 0.0828907117, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.100608945, vec2(0.0526420474, 0.047565531), 0.0828907117, false);
    const ivec2 o3 = ivec2(1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.0361333042, vec2(0.0390344299, 0.0357595608), 0.103416756, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.0361333042, vec2(0.0390344299, 0.0357595608), 0.103416756, false);
    const ivec2 o4 = ivec2(-1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.048534248, vec2(0.0365634896, 0.0336491503), 0.0984940454, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.048534248, vec2(0.0365634896, 0.0336491503), 0.0984940454, false);
#elif MOMENT_LEVEL == 4
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.00791276619, vec2(0.0), 1.0, true);
    const vec2 v1 = vec2(0.728588462, -0.204328239);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.0601935908, vec2(1.72167492, 1.37601554), 0.139235079, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.0601935908, vec2(1.72167492, 1.37601554), 0.139235079, false);
    const vec2 v2 = vec2(-0.503749669, 1.80255151);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.132503197, vec2(0.698773086, 0.558325887), 0.170913756, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.132503197, vec2(0.698773086, 0.558325887), 0.170913756, false);
    const vec2 v3 = vec2(-1.30099142, -2.09891224);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.155142605, vec2(0.707026184, 0.568333268), 0.181528479, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.155142605, vec2(0.707026184, 0.568333268), 0.181528479, false);
    const vec2 v4 = vec2(2.81442189, -1.37414551);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.148204222, vec2(0.55047673, 0.459840178), 0.200993031, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.148204222, vec2(0.55047673, 0.459840178), 0.200993031, false);
#elif MOMENT_LEVEL == 5
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.0182915963, vec2(0.0), 1.0, true);
    const vec2 v1 = vec2(1.56621194, 0.192070276);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.0912478492, vec2(0.289311707, 0.266437173), 0.55136776, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.0912478492, vec2(0.289311707, 0.266437173), 0.55136776, false);
    const vec2 v2 = vec2(-0.621382594, 3.5569582);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.124108046, vec2(0.273605913, 0.236957118), 0.535358369, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.124108046, vec2(0.273605913, 0.236957118), 0.535358369, false);
    const vec2 v3 = vec2(-3.2207768, -4.64342737);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.1517248, vec2(0.315915287, 0.275467068), 0.484691888, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.1517248, vec2(0.315915287, 0.275467068), 0.484691888, false);
    const vec2 v4 = vec2(5.16401768, -2.27265263);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.1237735, vec2(0.26084736, 0.217668176), 0.464102745, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.1237735, vec2(0.26084736, 0.217668176), 0.464102745, false);
#elif MOMENT_LEVEL == 6
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.0265062321, vec2(0.0), 1.0, true);
    const vec2 v1 = vec2(4.59828043, 0.21125634);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.0912269652, vec2(0.324415743, 0.301668793), 0.434864163, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.0912269652, vec2(0.324415743, 0.301668793), 0.434864163, false);
    const vec2 v2 = vec2(-2.33712888, 8.47705364);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.13272728, vec2(0.381180078, 0.390246004), 0.414277822, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.13272728, vec2(0.381180078, 0.390246004), 0.414277822, false);
    const vec2 v3 = vec2(-6.68302298, -10.4751816);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.141584113, vec2(0.378086329, 0.345059335), 0.404755741, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.141584113, vec2(0.378086329, 0.345059335), 0.404755741, false);
    const vec2 v4 = vec2(10.6710968, -4.15384865);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.121208519, vec2(0.36272347, 0.323439091), 0.386877865, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.121208519, vec2(0.36272347, 0.323439091), 0.386877865, false);
#endif
}

#undef MOMENT_PROBE_SUM
#undef MOMENT_PROBE_CENTER
#undef MOMENT_PROBE_POPULATION
#undef MOMENT_PROBE_WEIGHT
