// Each row holds one symmetric pair. Mass is per tap, offsets are in input texels.
// Model SHA-256: 5038117a599b3d6671296f056f119c54137b03051bef41e6ea9d521695c2714d
const float momentSpatialPrior = 1.97131765;

#if MOMENT_LEVEL == 1
const float momentSpatialDonorScale = 0.997497559;
const float momentCenterMass = 0.170945123;
const float momentCenterLoading = 0.195815012;
const MomentTapPair momentPair0 = MomentTapPair(vec2(1.0, 0.0), vec2(0.20860213, 0.181567758), 0.122209333, 0.192665562);
const MomentTapPair momentPair1 = MomentTapPair(vec2(0.0, 1.0), vec2(0.286609799, 0.270510972), 0.119385622, 0.370446384);
const MomentTapPair momentPair2 = MomentTapPair(vec2(1.0, 1.0), vec2(0.222387493, 0.38661781), 0.0789011121, 0.403380096);
const MomentTapPair momentPair3 = MomentTapPair(vec2(1.0, -1.0), vec2(0.35983476, 0.174772054), 0.0940313563, 0.491514802);
#elif MOMENT_LEVEL == 2
const float momentSpatialDonorScale = 0.974336803;
const float momentCenterMass = 0.164035335;
const float momentCenterLoading = 0.0775976777;
const MomentTapPair momentPair0 = MomentTapPair(vec2(3.0, 0.0), vec2(0.381073952, 0.343863517), 0.0696886256, 0.589906871);
const MomentTapPair momentPair1 = MomentTapPair(vec2(0.0, 3.0), vec2(0.362488449, 0.32037285), 0.0698225424, 0.568889916);
const MomentTapPair momentPair2 = MomentTapPair(vec2(3.0, 3.0), vec2(0.420958638, 0.36946401), 0.130200982, 0.74528724);
const MomentTapPair momentPair3 = MomentTapPair(vec2(3.0, -3.0), vec2(0.376824617, 0.403549522), 0.14827022, 0.697986364);
#elif MOMENT_LEVEL == 4
const float momentSpatialDonorScale = 15.5109043;
const float momentCenterMass = 0.114289291;
const float momentCenterLoading = 0.366392702;
const MomentTapPair momentPair0 = MomentTapPair(vec2(2.875, 0.0), vec2(0.647362888, 0.473919511), 0.125712067, 0.982663453);
const MomentTapPair momentPair1 = MomentTapPair(vec2(2.032932, 2.032932), vec2(0.427719414, 0.638801336), 0.0994859189, 0.486509264);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 2.875), vec2(0.663199127, 0.191063091), 0.0947071686, 0.448941469);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-2.032932, 2.032932), vec2(0.629706621, 0.444084316), 0.122950234, 0.765345573);
#elif MOMENT_LEVEL == 5
const float momentSpatialDonorScale = 5.91635513;
const float momentCenterMass = 0.0346487723;
const float momentCenterLoading = 0.382396489;
const MomentTapPair momentPair0 = MomentTapPair(vec2(5.125, 0.0), vec2(0.737509906, 0.747958183), 0.157855049, 0.779070675);
const MomentTapPair momentPair1 = MomentTapPair(vec2(3.62392225, 3.62392225), vec2(0.600166142, 0.531526148), 0.047463797, 0.198529303);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 5.125), vec2(0.763024747, 0.751678944), 0.15281947, 0.567845285);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-3.62392225, 3.62392225), vec2(0.774528325, 0.671443045), 0.124537326, 0.424651951);
#elif MOMENT_LEVEL == 6
const float momentSpatialDonorScale = 1.82624531;
const float momentCenterMass = 0.0306784883;
const float momentCenterLoading = 0.999999821;
const MomentTapPair momentPair0 = MomentTapPair(vec2(4.875, 0.0), vec2(0.871965826, 0.620557964), 0.133207247, 0.504546642);
const MomentTapPair momentPair1 = MomentTapPair(vec2(3.44714556, 3.44714556), vec2(0.876537859, 0.589422166), 0.128782272, 0.354225129);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 4.875), vec2(0.729477942, 0.761011958), 0.131674573, 0.445426524);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-3.44714556, 3.44714556), vec2(0.868655741, 0.524461329), 0.0909966603, 0.469674587);
#else
#error Unsupported spatial filter level
#endif
