// Shared loop body, included inside the eight-tap spatial loop after bounds
// rejection and the kernelWeight declaration. Uses the center guide prepared
// by the schedule; updates the single lighting accumulator.
// Keep rejection as loop continue: a function with early returns changes the
// driver's control-flow lowering and regresses the large kernel on NVIDIA.
// Expression ordering preserves the established FP32 rejection calculation.

uvec4 sampleGeometryWords = denoiserSpatialLoadGeometryWords(samplePixel);
uvec4 sampleSignalWords = denoiserSpatialLoadSignalWords(samplePixel);
if (!denoiserSpatialGeometryWordsValid(sampleGeometryWords)
        || !denoiserSpatialPreparedSignalWordsValid(sampleSignalWords))
    continue;

vec3 samplePrimaryRay;
float sampleSurfaceDistance;
float sampleEffectiveSamples;
denoiserSpatialDecodeSampleGeometry(sampleGeometryWords, samplePixel,
    samplePrimaryRay, sampleSurfaceDistance,
    sampleEffectiveSamples);
if (!statisticsValidEffectiveSampleCount(sampleEffectiveSamples))
    continue;
float surfaceGeometryExponent =
    denoiserSpatialAxialDistanceExponent(
        centerGeometry.surfacePlaneOffset,
        centerGeometry.geometryNormal, samplePrimaryRay,
        sampleSurfaceDistance, surfaceRejectionScale);

DenoiserMaxEntSignal sampleSignal = denoiserUnpackMaxEntSignalTrusted(sampleSignalWords);
float sampleRejectionSigma = sampleSignal.CoCg.x;
float lightDistanceSq = maxentLightSampleDistanceSq(
    centerMetric, maxentPrepareLightMetric(sampleSignal.maxEntY));
float virtualDistanceWeight;
float weight = denoiserSpatialFilterWeight(lightDistanceSq,
        sampleSignal,
        centerRejectionSigma, sampleRejectionSigma, samplePrimaryRay,
        surfaceGeometryExponent,
        kernelWeight,
        lightDifferenceScale,
        virtualDistanceAlpha, centerVirtualPosition,
        centerVirtualNormal, virtualRejectionScale,
        virtualDistanceWeight);
denoiserGateAccumulate(accum, sampleSignal, weight,
    virtualDistanceWeight);
