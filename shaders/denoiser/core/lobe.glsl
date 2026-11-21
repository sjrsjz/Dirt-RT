#ifndef DIRT_MOMENT_LOBE_GLSL
#define DIRT_MOMENT_LOBE_GLSL

uniform usampler2D momentFilterTable;

float momentLobeDeficit(float r) {
    if (r <= 0.0) return 0.0;
    float r2 = r * r;
    float a = r2 * r2;
    if (a == 0.0) return 0.0;
    float k = (1.0 - a) / (1.0 + a);
    if (k < 0.25) {
        float power = k;
        float firstMoment = 0.0;
        for (int j = 0; j < 6; ++j) {
            firstMoment += 2.0 * power / float((2 * j + 1) * (2 * j + 3));
            power *= k * k;
        }
        return clamp(1.0 - firstMoment, 0.0, 1.0);
    }
    return clamp(2.0 * a * (a - 1.0 - 4.0 * log(r))
        / ((1.0 - a) * (1.0 - a)), 0.0, 1.0);
}

float momentLobeInverseTexel(int index) {
    uvec4 bytes = texelFetch(momentFilterTable, ivec2(index & 255, 256 + index / 256), 0);
    return uintBitsToFloat(bytes.x | (bytes.y << 8u) | (bytes.z << 16u) | (bytes.w << 24u));
}

float momentLobeRoughness(float deficit) {
    if (deficit <= 0.0) return 0.0;
    if (deficit >= 1.0) return 1.0;
    if (deficit >= 0.25) {
        float lookup = (deficit - 0.25) * (1024.0 / 0.75);
        int i = min(int(lookup), 1023);
        return mix(momentLobeInverseTexel(5121 + i), momentLobeInverseTexel(5122 + i),
            lookup - float(i));
    }
    float lookup = clamp((log2(deficit) + 160.0) * 32.0, 0.0, 5120.0);
    int i = min(int(lookup), 5119);
    return mix(momentLobeInverseTexel(i), momentLobeInverseTexel(i + 1), lookup - float(i));
}

struct MomentLobeSum {
    float mass;
    float deficit;
    float beta;
    vec3 mean;
    float trace;
};

void momentAddLobe(inout MomentLobeSum s, vec3 axis, float roughness, float w) {
    float d = momentLobeDeficit(roughness);
    float b = w * (1.0 - d);
    s.mass += w;
    s.deficit += w * d;
    if (b > 0.0) {
        float next = s.beta + b;
        vec3 delta = axis - s.mean;
        s.trace += b * s.beta / next * dot(delta, delta);
        s.mean += b / next * delta;
        s.beta = next;
    }
}

void momentFinishLobe(MomentLobeSum s, out vec3 axis, out float roughness) {
    float n = length(s.mean);
    float inverse = 1.0 / max(s.mass, 1e-20);
    float meanDeficit = s.deficit * inverse;
    float firstMoment = s.beta * inverse * n;
    // Weighted Welford form avoids cancellation when the mirror lobe is narrow.
    float d = (meanDeficit * (2.0 - meanDeficit)
        + s.beta * s.trace * inverse * inverse) / (1.0 + firstMoment);
    axis = n > 0.0 ? s.mean / n : vec3(0.0, 0.0, 1.0);
    roughness = n > 0.0 ? momentLobeRoughness(d) : 1.0;
}

float momentResponseRoughnessGain(float roughness) {
    float t = -log(clamp(roughness, 0.007, 1.0));
    return exp(t * (0.3262 + t * (-0.1858 + t * 0.05097))
        / (1.0 + t * (-0.5099 + t * 0.07817)));
}

#endif
