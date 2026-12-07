// Trained on the geometry-weighted 4x4 probe input. Offsets are in probe texels.
// Model SHA-256: 6fb286ef414fb1cd66f5308f4558366bcf4205185af96f5c39681b5069b931fa
// Spatial light weight: exp(-x^2)
const float momentSpatialPrior = 0.678136468;

#if MOMENT_LEVEL == 1
const float momentSpatialCenterVarianceScale = 1.65752512;
const float momentSpatialTapVarianceScale = 0.342474878;
#elif MOMENT_LEVEL == 2
const float momentSpatialCenterVarianceScale = 1.61330006;
const float momentSpatialTapVarianceScale = 0.386699945;
#elif MOMENT_LEVEL == 4
const float momentSpatialCenterVarianceScale = 0.977298617;
const float momentSpatialTapVarianceScale = 1.02270138;
#elif MOMENT_LEVEL == 5
const float momentSpatialCenterVarianceScale = 1.37188047;
const float momentSpatialTapVarianceScale = 0.628119528;
#elif MOMENT_LEVEL == 6
const float momentSpatialCenterVarianceScale = 1.35089004;
const float momentSpatialTapVarianceScale = 0.64910996;
#endif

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
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.204490572, vec2(0.0), 0.0299973022, true);
    const ivec2 o1 = ivec2(0, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.123540178, vec2(0.171567515, 0.806175768), 0.589294791, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.123540178, vec2(0.171567515, 0.806175768), 0.589294791, false);
    const ivec2 o2 = ivec2(1, 0);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.235697031, vec2(0.173375502, 0.509860396), 0.315646559, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.235697031, vec2(0.173375502, 0.509860396), 0.315646559, false);
    const ivec2 o3 = ivec2(1, -1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.0210768208, vec2(0.155179918, 0.0389377065), 0.397987425, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.0210768208, vec2(0.155179918, 0.0389377065), 0.397987425, false);
    const ivec2 o4 = ivec2(0, -2);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.0174407233, vec2(0.0117704123, 0.0753914043), 0.463581145, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.0174407233, vec2(0.0117704123, 0.0753914043), 0.463581145, false);
#elif MOMENT_LEVEL == 2
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.190360606, vec2(0.0), 0.814806342, true);
    const ivec2 o1 = ivec2(0, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.370438576, vec2(0.325587124, 0.696233749), 0.578240335, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.370438576, vec2(0.325587124, 0.696233749), 0.578240335, false);
    const ivec2 o2 = ivec2(0, -2);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.0159764532, vec2(0.263991505, 0.260055542), 0.553166151, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.0159764532, vec2(0.263991505, 0.260055542), 0.553166151, false);
    const ivec2 o3 = ivec2(-1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.0067815748, vec2(0.271217436, 0.0678714067), 0.305148005, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.0067815748, vec2(0.271217436, 0.0678714067), 0.305148005, false);
    const ivec2 o4 = ivec2(1, 1);
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.0116230827, vec2(0.0898922384, 0.328182012), 0.49611485, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.0116230827, vec2(0.0898922384, 0.328182012), 0.49611485, false);
#elif MOMENT_LEVEL == 4
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.199952558, vec2(0.0), 0.114263289, true);
    const vec2 v1 = vec2(2.38157606, -1.53851509);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.0879462734, vec2(0.0953216404, 0.205175906), 0.00127196638, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.0879462734, vec2(0.0953216404, 0.205175906), 0.00127196638, false);
    const vec2 v2 = vec2(1.74081695, -3.75340366);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.0382807627, vec2(0.0735228956, 0.363167793), 0.524909735, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.0382807627, vec2(0.0735228956, 0.363167793), 0.524909735, false);
    const vec2 v3 = vec2(3.32091117, -2.49523115);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.0392215624, vec2(0.259276092, 0.227246433), 0.119184986, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.0392215624, vec2(0.259276092, 0.227246433), 0.119184986, false);
    const vec2 v4 = vec2(-0.982617915, -2.01549721);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.234575123, vec2(0.37637037, 0.189821154), 0.25261271, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.234575123, vec2(0.37637037, 0.189821154), 0.25261271, false);
#elif MOMENT_LEVEL == 5
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.0461917669, vec2(0.0), 0.535552859, true);
    const vec2 v1 = vec2(-7.41787338, 1.38260901);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.056867037, vec2(0.597038388, 0.176966682), 0.0342957638, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.056867037, vec2(0.597038388, 0.176966682), 0.0342957638, false);
    const vec2 v2 = vec2(3.62232113, -3.32938719);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.1210014, vec2(0.315172404, 0.676755488), 0.722110748, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.1210014, vec2(0.315172404, 0.676755488), 0.722110748, false);
    const vec2 v3 = vec2(-2.35491991, 1.80645192);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.209153846, vec2(0.361113608, 0.800932109), 0.414047688, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.209153846, vec2(0.361113608, 0.800932109), 0.414047688, false);
    const vec2 v4 = vec2(-5.90569258, 1.05578482);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.0898818001, vec2(0.448057026, 0.511095822), 0.491079241, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.0898818001, vec2(0.448057026, 0.511095822), 0.491079241, false);
#elif MOMENT_LEVEL == 6
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size, 0.0475872234, vec2(0.0), 0.326233506, true);
    const vec2 v1 = vec2(5.55226421, 9.35813808);
    ivec2 o1 = ivec2(roundEven(vec2(cs * v1.x - sn * v1.y, sn * v1.x + cs * v1.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o1, size, 0.0920892954, vec2(0.18147783, 0.657298446), 0.000555901555, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o1, size, 0.0920892954, vec2(0.18147783, 0.657298446), 0.000555901555, false);
    const vec2 v2 = vec2(11.4952393, 0.486763656);
    ivec2 o2 = ivec2(roundEven(vec2(cs * v2.x - sn * v2.y, sn * v2.x + cs * v2.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o2, size, 0.198331043, vec2(0.232309639, 0.729313314), 0.00119167939, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o2, size, 0.198331043, vec2(0.232309639, 0.729313314), 0.00119167939, false);
    const vec2 v3 = vec2(-0.989377916, 0.349188477);
    ivec2 o3 = ivec2(roundEven(vec2(cs * v3.x - sn * v3.y, sn * v3.x + cs * v3.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o3, size, 0.121944353, vec2(0.790330172, 0.49491626), 0.0085246861, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o3, size, 0.121944353, vec2(0.790330172, 0.49491626), 0.0085246861, false);
    const vec2 v4 = vec2(1.83740246, -2.11012983);
    ivec2 o4 = ivec2(roundEven(vec2(cs * v4.x - sn * v4.y, sn * v4.x + cs * v4.y)));
    momentSpatialTap(sum, center, centerPopulation, guide, p, o4, size, 0.0638416633, vec2(0.327057749, 0.573306918), 0.0611809418, false);
    momentSpatialTap(sum, center, centerPopulation, guide, p, -o4, size, 0.0638416633, vec2(0.327057749, 0.573306918), 0.0611809418, false);
#endif
}

#undef MOMENT_PROBE_SUM
#undef MOMENT_PROBE_CENTER
#undef MOMENT_PROBE_POPULATION
#undef MOMENT_PROBE_WEIGHT
