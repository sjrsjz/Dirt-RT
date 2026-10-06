// Shared loop body, included inside the eight-tap spatial loop after bounds
// rejection and the kernelWeight declaration. Uses the center guide prepared
// by the schedule; updates the single lighting accumulator.
// Keep rejection as loop continue: a function with early returns changes the
// driver's control-flow lowering and regresses the large kernel on NVIDIA.
// Kernel-specific expression ordering preserves the existing FP32 rounding.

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
#ifdef MAXENT_RESULT_SMALL_KERNEL
vec3 sampleSurfacePosition = samplePrimaryRay
        * sampleSurfaceDistance;
float surfaceGeometryExponent = surfaceRejectionScale
        * abs(dot(centerGeometry.geometryNormal, sampleSurfacePosition)
                - centerGeometry.surfacePlaneOffset);
#else
float surfaceGeometryExponent =
    denoiserSpatialAxialDistanceExponent(
        centerGeometry.surfacePlaneOffset,
        centerGeometry.geometryNormal, samplePrimaryRay,
        sampleSurfaceDistance, surfaceRejectionScale);
#endif

DenoiserMaxEntSignal sampleSignal = denoiserUnpackMaxEntSignalTrusted(sampleSignalWords);
MaxEntLightMetric sampleMetric = maxentPrepareLightMetric(sampleSignal.maxEntY);
float sampleRejectionSigma = sampleSignal.standardDeviation;
float lightDistanceSq = maxentLightSampleDistanceSq(centerMetric, sampleMetric);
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
denoiserResultAccumulate(accum, sampleSignal, weight,
    virtualDistanceWeight);
