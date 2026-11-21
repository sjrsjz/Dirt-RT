// Frozen JointSplit kernel and correlation coefficients.
// SHA-256: 10a1a323717fb47ed7e3b1cd11cc822339e77ae9e51e3521cf9fbed32f61a2bc
void momentFilterTaps(inout MomentSpatialSum sum, MomentState center,
        vec2 variance, MomentSpatialGuide guide, ivec2 p, ivec2 size) {
#if MOMENT_PROBE
    const ivec2 o0 = ivec2(0);
    const float f0 = 1.0;
    ivec2 o1, o2, o3, o4, o5, o6, o7, o8;
    float f1, f2, f3, f4, f5, f6, f7, f8;
    float b0, b1, b2, b3, b4, b5, b6, b7, b8;
#endif
#if MOMENT_LEVEL == 1
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.21003848314285278, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.21003848314285278, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(0.6612542271614075, 0.7508842945098877);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.29166117310523987;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10166969150304794, vec2(0.11772722750902176, 0.09022928774356842), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10166969150304794, vec2(0.11772722750902176, 0.09022928774356842), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10166969150304794, vec2(0.11772722750902176, 0.09022928774356842), 0.29166117310523987, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10166969150304794, vec2(0.11772722750902176, 0.09022928774356842), 0.29166117310523987, false);
#endif
    }
    {
        const vec2 v = vec2(-0.23186080157756805, 1.4899389743804932);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.30259057879447937;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09513279050588608, vec2(0.12013419717550278, 0.09207423031330109), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09513279050588608, vec2(0.12013419717550278, 0.09207423031330109), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09513279050588608, vec2(0.12013419717550278, 0.09207423031330109), 0.30259057879447937, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09513279050588608, vec2(0.12013419717550278, 0.09207423031330109), 0.30259057879447937, false);
#endif
    }
    {
        const vec2 v = vec2(2.487241744995117, 2.3064804077148438);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.0012044537579640746;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09199122339487076, vec2(0.04637812450528145, 0.042234521359205246), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09199122339487076, vec2(0.04637812450528145, 0.042234521359205246), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09199122339487076, vec2(0.04637812450528145, 0.042234521359205246), 0.0012044537579640746, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09199122339487076, vec2(0.04637812450528145, 0.042234521359205246), 0.0012044537579640746, false);
#endif
    }
    {
        const vec2 v = vec2(-1.499211311340332, 1.4611303806304932);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.0007375446730293334;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10618705302476883, vec2(0.044695135205984116, 0.040478259325027466), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10618705302476883, vec2(0.044695135205984116, 0.040478259325027466), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10618705302476883, vec2(0.044695135205984116, 0.040478259325027466), 0.0007375446730293334, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10618705302476883, vec2(0.044695135205984116, 0.040478259325027466), 0.0007375446730293334, false);
#endif
    }
#elif MOMENT_LEVEL == 2
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.1917024403810501, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.1917024403810501, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(2.427804708480835, -0.4522338807582855);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.21733231842517853;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1022893413901329, vec2(0.0491153746843338, 0.045440804213285446), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1022893413901329, vec2(0.0491153746843338, 0.045440804213285446), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1022893413901329, vec2(0.0491153746843338, 0.045440804213285446), 0.21733231842517853, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1022893413901329, vec2(0.0491153746843338, 0.045440804213285446), 0.21733231842517853, false);
#endif
    }
    {
        const vec2 v = vec2(-0.4947221875190735, 1.4153170585632324);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.17900598049163818;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.12501730024814606, vec2(0.04702278971672058, 0.043430525809526443), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.12501730024814606, vec2(0.04702278971672058, 0.043430525809526443), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.12501730024814606, vec2(0.04702278971672058, 0.043430525809526443), 0.17900598049163818, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.12501730024814606, vec2(0.04702278971672058, 0.043430525809526443), 0.17900598049163818, false);
#endif
    }
    {
        const vec2 v = vec2(2.493069648742676, 1.5017199516296387);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.003019337309524417;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08943921327590942, vec2(0.02698010951280594, 0.024812906980514526), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08943921327590942, vec2(0.02698010951280594, 0.024812906980514526), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08943921327590942, vec2(0.02698010951280594, 0.024812906980514526), 0.003019337309524417, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08943921327590942, vec2(0.02698010951280594, 0.024812906980514526), 0.003019337309524417, false);
#endif
    }
    {
        const vec2 v = vec2(-1.5003339052200317, 2.3615963459014893);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.0027378201484680176;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08740294724702835, vec2(0.02658497728407383, 0.024396194145083427), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08740294724702835, vec2(0.02658497728407383, 0.024396194145083427), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08740294724702835, vec2(0.02658497728407383, 0.024396194145083427), 0.0027378201484680176, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08740294724702835, vec2(0.02658497728407383, 0.024396194145083427), 0.0027378201484680176, false);
#endif
    }
#elif MOMENT_LEVEL == 3
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.19902224838733673, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.19902224838733673, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(3.469196081161499, 0.5005967617034912);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.6144412755966187;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.11425045132637024, vec2(0.039315782487392426, 0.03381134197115898), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.11425045132637024, vec2(0.039315782487392426, 0.03381134197115898), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.11425045132637024, vec2(0.039315782487392426, 0.03381134197115898), 0.6144412755966187, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.11425045132637024, vec2(0.039315782487392426, 0.03381134197115898), 0.6144412755966187, false);
#endif
    }
    {
        const vec2 v = vec2(-0.32757243514060974, 4.491641044616699);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.5631754994392395;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1030416488647461, vec2(0.038658592849969864, 0.03349180892109871), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1030416488647461, vec2(0.038658592849969864, 0.03349180892109871), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1030416488647461, vec2(0.038658592849969864, 0.03349180892109871), 0.5631754994392395, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1030416488647461, vec2(0.038658592849969864, 0.03349180892109871), 0.5631754994392395, false);
#endif
    }
    {
        const vec2 v = vec2(3.5012171268463135, 4.51735258102417);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.05369526892900467;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08676043152809143, vec2(0.058797478675842285, 0.05021163448691368), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08676043152809143, vec2(0.058797478675842285, 0.05021163448691368), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08676043152809143, vec2(0.058797478675842285, 0.05021163448691368), 0.05369526892900467, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08676043152809143, vec2(0.058797478675842285, 0.05021163448691368), 0.05369526892900467, false);
#endif
    }
    {
        const vec2 v = vec2(-4.503880023956299, 3.524691104888916);
        const ivec2 offset = ivec2(roundEven(v));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.029478615149855614;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09643634408712387, vec2(0.06059246137738228, 0.0512114092707634), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09643634408712387, vec2(0.06059246137738228, 0.0512114092707634), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09643634408712387, vec2(0.06059246137738228, 0.0512114092707634), 0.029478615149855614, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09643634408712387, vec2(0.06059246137738228, 0.0512114092707634), 0.029478615149855614, false);
#endif
    }
#elif MOMENT_LEVEL == 4
    uint code = texelFetch(momentFilterTable, p & 255, 0).x;
#if !MOMENT_PROBE
    code = (code + ((uint(frame_id) * 0x9e3779b9u) >> 24u)) & 255u;
#endif
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.002396141877397895, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.002396141877397895, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(2.914353847503662, -0.8173129558563232);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.009889578446745872;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08754105865955353, vec2(0.47258228063583374, 0.42219963669776917), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08754105865955353, vec2(0.47258228063583374, 0.42219963669776917), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.08754105865955353, vec2(0.47258228063583374, 0.42219963669776917), 0.009889578446745872, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.08754105865955353, vec2(0.47258228063583374, 0.42219963669776917), 0.009889578446745872, false);
#endif
    }
    {
        const vec2 v = vec2(-2.0149986743927, 7.210206031799316);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.0337476022541523;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09534549713134766, vec2(0.4178779721260071, 0.35938382148742676), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09534549713134766, vec2(0.4178779721260071, 0.35938382148742676), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.09534549713134766, vec2(0.4178779721260071, 0.35938382148742676), 0.0337476022541523, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.09534549713134766, vec2(0.4178779721260071, 0.35938382148742676), 0.0337476022541523, false);
#endif
    }
    {
        const vec2 v = vec2(-5.203965663909912, -8.395648956298828);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.033161941915750504;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1537635624408722, vec2(0.3242581784725189, 0.2666255533695221), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1537635624408722, vec2(0.3242581784725189, 0.2666255533695221), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1537635624408722, vec2(0.3242581784725189, 0.2666255533695221), 0.033161941915750504, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1537635624408722, vec2(0.3242581784725189, 0.2666255533695221), 0.033161941915750504, false);
#endif
    }
    {
        const vec2 v = vec2(11.25768756866455, -5.49658203125);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.0681791752576828;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.16215181350708008, vec2(0.26803743839263916, 0.2177017629146576), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.16215181350708008, vec2(0.26803743839263916, 0.2177017629146576), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.16215181350708008, vec2(0.26803743839263916, 0.2177017629146576), 0.0681791752576828, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.16215181350708008, vec2(0.26803743839263916, 0.2177017629146576), 0.0681791752576828, false);
#endif
    }
#elif MOMENT_LEVEL == 5
    uint code = texelFetch(momentFilterTable, p & 255, 0).y;
#if !MOMENT_PROBE
    code = (code + ((uint(frame_id) * 0x6a09e667u) >> 24u)) & 255u;
#endif
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.036218028515577316, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.036218028515577316, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(6.264847755432129, 0.768281102180481);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.4996989965438843;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.07548749446868896, vec2(0.287330687046051, 0.2664434015750885), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.07548749446868896, vec2(0.287330687046051, 0.2664434015750885), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.07548749446868896, vec2(0.287330687046051, 0.2664434015750885), 0.4996989965438843, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.07548749446868896, vec2(0.287330687046051, 0.2664434015750885), 0.4996989965438843, false);
#endif
    }
    {
        const vec2 v = vec2(-2.485530376434326, 14.227832794189453);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.43183276057243347;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10471384972333908, vec2(0.2891254425048828, 0.2638601064682007), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10471384972333908, vec2(0.2891254425048828, 0.2638601064682007), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.10471384972333908, vec2(0.2891254425048828, 0.2638601064682007), 0.43183276057243347, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.10471384972333908, vec2(0.2891254425048828, 0.2638601064682007), 0.43183276057243347, false);
#endif
    }
    {
        const vec2 v = vec2(-12.88310718536377, -18.57370948791504);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.346261203289032;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.14660656452178955, vec2(0.3514522612094879, 0.311234712600708), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.14660656452178955, vec2(0.3514522612094879, 0.311234712600708), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.14660656452178955, vec2(0.3514522612094879, 0.311234712600708), 0.346261203289032, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.14660656452178955, vec2(0.3514522612094879, 0.311234712600708), 0.346261203289032, false);
#endif
    }
    {
        const vec2 v = vec2(20.656070709228516, -9.09061050415039);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.3420339822769165;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1550830602645874, vec2(0.34655457735061646, 0.3066643476486206), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1550830602645874, vec2(0.34655457735061646, 0.3066643476486206), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1550830602645874, vec2(0.34655457735061646, 0.3066643476486206), 0.3420339822769165, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1550830602645874, vec2(0.34655457735061646, 0.3066643476486206), 0.3420339822769165, false);
#endif
    }
#elif MOMENT_LEVEL == 6
    uint code = texelFetch(momentFilterTable, p & 255, 0).z;
    float angle = (float(code) + 0.5) * 0.02454369260617026;
    float sn = sin(angle), cs = cos(angle);
#if MOMENT_PROBE
    b0 = momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.07619971036911011, vec2(0.0, 0.0), 1.0, true);
#else
    momentSpatialTap(sum, center, variance, guide, p, ivec2(0), size, 0.07619971036911011, vec2(0.0, 0.0), 1.0, true);
#endif
    {
        const vec2 v = vec2(18.39312171936035, 0.845025360584259);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.20714537799358368;
        o1 = offset; o5 = -offset;
        f1 = factor; f5 = factor;
        b1 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.05844200775027275, vec2(0.4531203508377075, 0.4390786588191986), factor, false);
        b5 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.05844200775027275, vec2(0.4531203508377075, 0.4390786588191986), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.05844200775027275, vec2(0.4531203508377075, 0.4390786588191986), 0.20714537799358368, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.05844200775027275, vec2(0.4531203508377075, 0.4390786588191986), 0.20714537799358368, false);
#endif
    }
    {
        const vec2 v = vec2(-9.348515510559082, 33.9082145690918);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.22480343282222748;
        o2 = offset; o6 = -offset;
        f2 = factor; f6 = factor;
        b2 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.11390302330255508, vec2(0.40514007210731506, 0.39619526267051697), factor, false);
        b6 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.11390302330255508, vec2(0.40514007210731506, 0.39619526267051697), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.11390302330255508, vec2(0.40514007210731506, 0.39619526267051697), 0.22480343282222748, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.11390302330255508, vec2(0.40514007210731506, 0.39619526267051697), 0.22480343282222748, false);
#endif
    }
    {
        const vec2 v = vec2(-26.732091903686523, -41.900726318359375);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.21441979706287384;
        o3 = offset; o7 = -offset;
        f3 = factor; f7 = factor;
        b3 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1489168405532837, vec2(0.3943621814250946, 0.38915273547172546), factor, false);
        b7 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1489168405532837, vec2(0.3943621814250946, 0.38915273547172546), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1489168405532837, vec2(0.3943621814250946, 0.38915273547172546), 0.21441979706287384, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1489168405532837, vec2(0.3943621814250946, 0.38915273547172546), 0.21441979706287384, false);
#endif
    }
    {
        const vec2 v = vec2(42.68438720703125, -16.615394592285156);
        vec2 rotated = vec2(cs * v.x - sn * v.y, sn * v.x + cs * v.y);
#if MOMENT_PROBE
        rotated *= 0.25 * MOMENT_PROBE_RADIUS;
#endif
        ivec2 offset = ivec2(roundEven(rotated));
#if MOMENT_PROBE
        float factor = all(equal(offset, ivec2(0))) ? 1.0 : 0.20607857406139374;
        o4 = offset; o8 = -offset;
        f4 = factor; f8 = factor;
        b4 = momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1406382918357849, vec2(0.4041524827480316, 0.3983209729194641), factor, false);
        b8 = momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1406382918357849, vec2(0.4041524827480316, 0.3983209729194641), factor, false);
#else
        momentSpatialTap(sum, center, variance, guide, p, offset, size, 0.1406382918357849, vec2(0.4041524827480316, 0.3983209729194641), 0.20607857406139374, false);
        momentSpatialTap(sum, center, variance, guide, p, -offset, size, 0.1406382918357849, vec2(0.4041524827480316, 0.3983209729194641), 0.20607857406139374, false);
#endif
    }
#endif
#if MOMENT_PROBE
// Quantizing the low-resolution offsets can produce aliases. Their
// normalized noise is identical, so replace the factor correlation by 1.
    if (all(equal(o1, o0))) sum.diagonal += 2.0 * b1 * b0 * max(1.0 - f1 * f0, 0.0);
    if (all(equal(o2, o0))) sum.diagonal += 2.0 * b2 * b0 * max(1.0 - f2 * f0, 0.0);
    if (all(equal(o2, o1))) sum.diagonal += 2.0 * b2 * b1 * max(1.0 - f2 * f1, 0.0);
    if (all(equal(o3, o0))) sum.diagonal += 2.0 * b3 * b0 * max(1.0 - f3 * f0, 0.0);
    if (all(equal(o3, o1))) sum.diagonal += 2.0 * b3 * b1 * max(1.0 - f3 * f1, 0.0);
    if (all(equal(o3, o2))) sum.diagonal += 2.0 * b3 * b2 * max(1.0 - f3 * f2, 0.0);
    if (all(equal(o4, o0))) sum.diagonal += 2.0 * b4 * b0 * max(1.0 - f4 * f0, 0.0);
    if (all(equal(o4, o1))) sum.diagonal += 2.0 * b4 * b1 * max(1.0 - f4 * f1, 0.0);
    if (all(equal(o4, o2))) sum.diagonal += 2.0 * b4 * b2 * max(1.0 - f4 * f2, 0.0);
    if (all(equal(o4, o3))) sum.diagonal += 2.0 * b4 * b3 * max(1.0 - f4 * f3, 0.0);
    if (all(equal(o5, o0))) sum.diagonal += 2.0 * b5 * b0 * max(1.0 - f5 * f0, 0.0);
    if (all(equal(o5, o1))) sum.diagonal += 2.0 * b5 * b1 * max(1.0 - f5 * f1, 0.0);
    if (all(equal(o5, o2))) sum.diagonal += 2.0 * b5 * b2 * max(1.0 - f5 * f2, 0.0);
    if (all(equal(o5, o3))) sum.diagonal += 2.0 * b5 * b3 * max(1.0 - f5 * f3, 0.0);
    if (all(equal(o5, o4))) sum.diagonal += 2.0 * b5 * b4 * max(1.0 - f5 * f4, 0.0);
    if (all(equal(o6, o0))) sum.diagonal += 2.0 * b6 * b0 * max(1.0 - f6 * f0, 0.0);
    if (all(equal(o6, o1))) sum.diagonal += 2.0 * b6 * b1 * max(1.0 - f6 * f1, 0.0);
    if (all(equal(o6, o2))) sum.diagonal += 2.0 * b6 * b2 * max(1.0 - f6 * f2, 0.0);
    if (all(equal(o6, o3))) sum.diagonal += 2.0 * b6 * b3 * max(1.0 - f6 * f3, 0.0);
    if (all(equal(o6, o4))) sum.diagonal += 2.0 * b6 * b4 * max(1.0 - f6 * f4, 0.0);
    if (all(equal(o6, o5))) sum.diagonal += 2.0 * b6 * b5 * max(1.0 - f6 * f5, 0.0);
    if (all(equal(o7, o0))) sum.diagonal += 2.0 * b7 * b0 * max(1.0 - f7 * f0, 0.0);
    if (all(equal(o7, o1))) sum.diagonal += 2.0 * b7 * b1 * max(1.0 - f7 * f1, 0.0);
    if (all(equal(o7, o2))) sum.diagonal += 2.0 * b7 * b2 * max(1.0 - f7 * f2, 0.0);
    if (all(equal(o7, o3))) sum.diagonal += 2.0 * b7 * b3 * max(1.0 - f7 * f3, 0.0);
    if (all(equal(o7, o4))) sum.diagonal += 2.0 * b7 * b4 * max(1.0 - f7 * f4, 0.0);
    if (all(equal(o7, o5))) sum.diagonal += 2.0 * b7 * b5 * max(1.0 - f7 * f5, 0.0);
    if (all(equal(o7, o6))) sum.diagonal += 2.0 * b7 * b6 * max(1.0 - f7 * f6, 0.0);
    if (all(equal(o8, o0))) sum.diagonal += 2.0 * b8 * b0 * max(1.0 - f8 * f0, 0.0);
    if (all(equal(o8, o1))) sum.diagonal += 2.0 * b8 * b1 * max(1.0 - f8 * f1, 0.0);
    if (all(equal(o8, o2))) sum.diagonal += 2.0 * b8 * b2 * max(1.0 - f8 * f2, 0.0);
    if (all(equal(o8, o3))) sum.diagonal += 2.0 * b8 * b3 * max(1.0 - f8 * f3, 0.0);
    if (all(equal(o8, o4))) sum.diagonal += 2.0 * b8 * b4 * max(1.0 - f8 * f4, 0.0);
    if (all(equal(o8, o5))) sum.diagonal += 2.0 * b8 * b5 * max(1.0 - f8 * f5, 0.0);
    if (all(equal(o8, o6))) sum.diagonal += 2.0 * b8 * b6 * max(1.0 - f8 * f6, 0.0);
    if (all(equal(o8, o7))) sum.diagonal += 2.0 * b8 * b7 * max(1.0 - f8 * f7, 0.0);
#endif
}
