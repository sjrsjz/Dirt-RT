// Each row holds one symmetric pair. Mass is per tap, offsets are in input texels.
// Model SHA-256: 1fd96e03387776ba31d5e8636d41ce45e85714b920f62ea8a3153a43280cb0a5
const float momentSpatialPrior = 2.16864681;

#if MOMENT_LEVEL == 1
const float momentSpatialKernelVariance = 0.612229869;
const float momentSpatialDonorScale = 0.682124019;
const float momentCenterMass = 0.15137127;
const float momentCenterLoading = 0.164628044;
const MomentTapPair momentPair0 = MomentTapPair(vec2(1.0, 0.0), vec2(0.340040475, 0.15948008), 0.11914289, 0.263560742);
const MomentTapPair momentPair1 = MomentTapPair(vec2(0.0, 1.0), vec2(0.122877903, 0.365726113), 0.117255911, 0.121434823);
const MomentTapPair momentPair2 = MomentTapPair(vec2(1.0, 1.0), vec2(0.148484468, 0.374538392), 0.0949131995, 0.00483694812);
const MomentTapPair momentPair3 = MomentTapPair(vec2(1.0, -1.0), vec2(0.319732696, 0.271996647), 0.0930023342, 0.183186144);
#elif MOMENT_LEVEL == 2
const float momentSpatialKernelVariance = 5.01560815;
const float momentSpatialDonorScale = 0.462645113;
const float momentCenterMass = 0.175077632;
const float momentCenterLoading = 0.0989123806;
const MomentTapPair momentPair0 = MomentTapPair(vec2(3.0, 0.0), vec2(0.331495076, 0.211264357), 0.131509066, 0.319577962);
const MomentTapPair momentPair1 = MomentTapPair(vec2(0.0, 3.0), vec2(0.337797582, 0.235721365), 0.136123568, 0.358206034);
const MomentTapPair momentPair2 = MomentTapPair(vec2(3.0, 3.0), vec2(0.221354187, 0.409825057), 0.0735820457, 0.503578484);
const MomentTapPair momentPair3 = MomentTapPair(vec2(3.0, -3.0), vec2(0.238124266, 0.37002176), 0.0712465346, 0.474183589);
#elif MOMENT_LEVEL == 3
const float momentSpatialKernelVariance = 25.9710479;
const float momentSpatialDonorScale = 1.37458003;
const float momentCenterMass = 0.22511445;
const float momentCenterLoading = 0.302584797;
const MomentTapPair momentPair0 = MomentTapPair(vec2(8.0, 0.0), vec2(0.384652317, 0.227177396), 0.131859526, 0.702245176);
const MomentTapPair momentPair1 = MomentTapPair(vec2(0.0, 8.0), vec2(0.284389555, 0.320524096), 0.108744331, 0.207143366);
const MomentTapPair momentPair2 = MomentTapPair(vec2(6.0, 6.0), vec2(0.325437576, 0.236232251), 0.0639059246, 0.593896687);
const MomentTapPair momentPair3 = MomentTapPair(vec2(6.0, -6.0), vec2(0.237074807, 0.398022264), 0.0829329789, 0.301214904);
#elif MOMENT_LEVEL == 4
const float momentSpatialKernelVariance = 84.951967;
const float momentSpatialDonorScale = 2.95171404;
const float momentCenterMass = 0.247380108;
const float momentCenterLoading = 0.117966376;
const MomentTapPair momentPair0 = MomentTapPair(vec2(15.0, 0.0), vec2(0.239475533, 0.478746593), 0.0974212289, 0.748660982);
const MomentTapPair momentPair1 = MomentTapPair(vec2(10.6066017, 10.6066017), vec2(0.237538546, 0.444198966), 0.075909853, 0.379827261);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 15.0), vec2(0.214250252, 0.500537872), 0.0934503451, 0.465111047);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-10.6066017, 10.6066017), vec2(0.337823004, 0.383934051), 0.109528504, 0.746472001);
#elif MOMENT_LEVEL == 5
const float momentSpatialKernelVariance = 167.602694;
const float momentSpatialDonorScale = 2.74048328;
const float momentCenterMass = 0.114530869;
const float momentCenterLoading = 0.525623977;
const MomentTapPair momentPair0 = MomentTapPair(vec2(19.5, 0.0), vec2(0.593403041, 0.257412344), 0.104557514, 0.51882875);
const MomentTapPair momentPair1 = MomentTapPair(vec2(13.7885818, 13.7885818), vec2(0.551295578, 0.418352842), 0.122581124, 0.61657542);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 19.5), vec2(0.569935501, 0.367101967), 0.112581193, 0.671829224);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-13.7885818, 13.7885818), vec2(0.417335361, 0.521663785), 0.103014708, 0.396003366);
#elif MOMENT_LEVEL == 6
const float momentSpatialKernelVariance = 283.749807;
const float momentSpatialDonorScale = 1.24761093;
const float momentCenterMass = 0.2233015;
const float momentCenterLoading = 0.174475849;
const MomentTapPair momentPair0 = MomentTapPair(vec2(27.0, 0.0), vec2(0.396906406, 0.33345896), 0.0411835909, 0.212375358);
const MomentTapPair momentPair1 = MomentTapPair(vec2(19.0918827, 19.0918827), vec2(0.604956567, 0.329956055), 0.125799552, 0.166137442);
const MomentTapPair momentPair2 = MomentTapPair(vec2(0.0, 27.0), vec2(0.611539125, 0.322448045), 0.100490287, 0.456838161);
const MomentTapPair momentPair3 = MomentTapPair(vec2(-19.0918827, 19.0918827), vec2(0.53041327, 0.475168705), 0.120875821, 0.180869535);
#else
#error Unsupported spatial filter level
#endif
