// Full-resolution exp(-x^2) model trained with center Neff.
// Pair parameters are mass, luminance coefficient, direction coefficient and factor loading.
// SHA-256: 6241ff1ea9b0b6d74be38d75a0e8c8a8fc11c68fa90a335b2ef3d75c1d26b488
const float momentSpatialPrior = 1.39747941;

void momentFilterTaps(inout MomentSpatialSum sum, MomentState center,
        vec2 centerPopulation, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_LEVEL == 1
    const float centerMass = 0.215214089;
    const vec4 pair0 = vec4(0.108919993, 0.17491065, 0.133799687, 0.0);
    const vec4 pair1 = vec4(0.111304216, 0.185226291, 0.142460898, 0.0);
    const vec4 pair2 = vec4(0.0688487664, 0.0608767495, 0.0551332459, 0.0);
    const vec4 pair3 = vec4(0.103319995, 0.057845071, 0.0524549969, 0.0);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
    const float centerMass = 0.212052271;
    const vec4 pair0 = vec4(0.119428858, 0.0705526471, 0.0656181499, 0.0);
    const vec4 pair1 = vec4(0.137196124, 0.0654476583, 0.0603991449, 0.0);
    const vec4 pair2 = vec4(0.0674874932, 0.0368092805, 0.033703506, 0.0);
    const vec4 pair3 = vec4(0.0698613822, 0.0334508307, 0.0305688679, 0.0);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
    const float centerMass = 0.218438208;
    const vec4 pair0 = vec4(0.0997845903, 0.0572717413, 0.0491038635, 0.731071413);
    const vec4 pair1 = vec4(0.101656504, 0.0593620874, 0.051208064, 0.612656713);
    const vec4 pair2 = vec4(0.0868124217, 0.0767305195, 0.0649259537, 0.237957388);
    const vec4 pair3 = vec4(0.10252738, 0.0795635283, 0.0669222921, 0.187558994);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
    const float centerMass = 0.00291158538;
    const vec4 pair0 = vec4(0.0844869465, 0.551946878, 0.492373198, 0.121261112);
    const vec4 pair1 = vec4(0.0985808894, 0.457478881, 0.393957019, 0.181890905);
    const vec4 pair2 = vec4(0.152917489, 0.364194334, 0.304329604, 0.192936465);
    const vec4 pair3 = vec4(0.162558913, 0.246695384, 0.197864652, 0.272742063);
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
    const float centerMass = 0.0404618308;
    const vec4 pair0 = vec4(0.0822872221, 0.252631366, 0.247295782, 0.580758512);
    const vec4 pair1 = vec4(0.10419073, 0.291342527, 0.272681683, 0.524754524);
    const vec4 pair2 = vec4(0.145562083, 0.321953446, 0.299029499, 0.454294354);
    const vec4 pair3 = vec4(0.147729054, 0.351898789, 0.315718055, 0.439337015);
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
    const float centerMass = 0.0801399797;
    const vec4 pair0 = vec4(0.0693359599, 0.311278194, 0.314531386, 0.3406066);
    const vec4 pair1 = vec4(0.117892988, 0.336257577, 0.340738595, 0.381823629);
    const vec4 pair2 = vec4(0.138931826, 0.368941724, 0.366579205, 0.366322845);
    const vec4 pair3 = vec4(0.133769214, 0.367573202, 0.371035159, 0.350140452);
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
    momentSpatialTap(sum, center, centerPopulation, guide, p, ivec2(0), size,
        centerMass, vec2(0.0), 1.0, true);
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
