"""Fit homogeneous gate overlap from actual GPU-snapped production taps.

Expand the three linear kernels into raw-pixel weights. Their squared norms
give exact unit-white-noise variance without Monte Carlo probe noise. Fit the
recursive constant-correlation closure, then check disjoint frames. Geometry
and adaptive light rejection are excluded: this is a structural approximation.
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import argparse
import json
import math
import re
import struct

import moderngl
import numpy as np

import audit_post_pipeline as audit

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / 'shaders'


def tap_shader(ctx, stage):
    source = audit.gl_source(TREE, f'composite{51 + stage}.csh')
    source = re.sub(r'void\s+main\s*\(\s*\)', 'void unusedGateMain()', source)
    source += '''
layout(std430, binding=7) buffer GateTaps { vec4 values[]; } gateTaps;
void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(uvec2(pixel), resolution_global))) return;
    float angle = denoiserGateRotationAngle(pixel);
    float cs = cos(angle), sn = sin(angle);
    mat2 rotation = mat2(cs, -sn, sn, cs)
        * (MAXENT_GATE_BASE_RADIUS_PIXELS * float(MAXENT_GATE_RADIUS_SCALE));
    uint index = uint(pixel.y) * resolution_global.x + uint(pixel.x);
    for (int i = 0; i < 8; ++i) {
        vec3 tap = DENOISER_GATE_NRD_SPECIAL_8[i];
        gateTaps.values[8u * index + uint(i)] = vec4(
            round(rotation * tap.xy), exp(-0.66 * tap.z * tap.z), angle);
    }
}
'''
    return ctx.compute_shader(source)


def summarize(values):
    return dict(min=float(min(values)), mean=float(np.mean(values)),
                max=float(max(values)))


def measure(ctx, shaders, radius, frames):
    margin = math.ceil(4 * radius) + 4
    side = 2 * margin + 64
    centers = [(margin + 8 + 16 * x, margin + 8 + 16 * y)
               for y in range(4) for x in range(4)]
    state = audit.frame_state(side, side)
    frame_buffer = ctx.buffer(state)
    tap_buffer = ctx.buffer(reserve=side * side * 8 * 16)
    frame_buffer.bind_to_storage_buffer(1)
    tap_buffer.bind_to_storage_buffer(7)
    rows = [[], [], []]
    rms = []
    previous_angles = None
    frame_change = []
    try:
        for frame in frames:
            struct.pack_into('i', state, 348, frame)
            frame_buffer.write(state)
            taps = []
            for shader in shaders:
                shader.run((side + 7) // 8, (side + 7) // 8)
                ctx.memory_barrier()
                taps.append(np.frombuffer(tap_buffer.read(), dtype='f4')
                            .reshape(side, side, 8, 4))
            angles = np.stack([tap[..., 0, 3] for tap in taps])
            assert np.all((angles >= 0) & (angles < math.pi / 2))
            assert all(np.unique(layer).size > side * side * .95 for layer in angles)
            assert np.mean(angles[0] != angles[1]) > .99
            if previous_angles is not None:
                fraction = float(np.mean(angles != previous_angles))
                assert fraction > .99
                frame_change.append(fraction)
            previous_angles = angles
            weights = np.r_[1., taps[0][0, 0, :, 2]].astype('f8')
            weights /= weights.sum()

            @lru_cache(maxsize=None)
            def kernel(stage, x, y):
                assert 0 <= x < side and 0 <= y < side, (stage, x, y)
                sources = [(x, y)] + [(x + int(dx), y + int(dy))
                    for dx, dy in taps[stage][y, x, :, :2]]
                output = defaultdict(float)
                for (sx, sy), weight in zip(sources, weights):
                    if stage == 0:
                        output[sx, sy] += weight
                    else:
                        for raw, raw_weight in kernel(stage - 1, sx, sy).items():
                            output[raw] += weight * raw_weight
                return dict(output)

            for x, y in centers:
                for stage in range(3):
                    expanded = kernel(stage, x, y)
                    assert abs(sum(expanded.values()) - 1) < 1e-12
                    rows[stage].append(sum(w * w for w in expanded.values()))
                    if stage == 2:
                        rms.append(math.sqrt(sum(w * ((sx-x)**2 + (sy-y)**2)
                            for (sx, sy), w in expanded.items())))
            kernel.cache_clear()
        return rows, float(weights @ weights), dict(
            samples_per_stage=len(rows[0]), frame_indices=list(frames),
            centers_per_frame=len(centers), final_rms_radius=summarize(rms),
            spatial_stage_and_temporal_rotation='passed',
            changed_angle_fraction=summarize(frame_change))
    finally:
        frame_buffer.release()
        tap_buffer.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=int, default=64)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'temp/gate_random_half_20261006/overlap.json')
    args = parser.parse_args()
    if args.frames < 4:
        parser.error('--frames must be at least 4')
    constants = (TREE / 'lib/lighting/denoiser/gate/constants.glsl').read_text()
    radius = float(re.search(r'MAXENT_GATE_BASE_RADIUS_PIXELS\s*=\s*([0-9.]+)',
                             constants)[1])
    ctx = moderngl.create_standalone_context(require=430)
    shaders = []
    try:
        shaders = [tap_shader(ctx, stage) for stage in range(3)]
        rows, independent_factor, fitting = measure(ctx, shaders, radius,
                                                   range(args.frames))
        holdout, _, validation = measure(ctx, shaders, radius,
            range(10000, 10000 + args.frames // 2))
        correlations, prediction, stage_report = [], 1., []
        for stage, values in enumerate(rows):
            target = float(np.mean(values))
            rho = (target / prediction - independent_factor) / (1-independent_factor)
            rho = min(max(rho, 0.), 1.)
            prediction *= independent_factor + rho * (1-independent_factor)
            correlations.append(rho)
            stage_report.append(dict(stage=stage, correlation=rho,
                exact_variance=summarize(values), predicted_variance=prediction,
                holdout_variance=summarize(holdout[stage]),
                predicted_over_holdout=prediction / float(np.mean(holdout[stage]))))
        report = dict(gpu=ctx.info['GL_RENDERER'], base_radius_pixels=radius,
            stage_radii_pixels=[radius, radius, 2*radius],
            model='homogeneous, all taps accepted, independent raw unit variance',
            tap_source='production gate rotation, kernel, FP32 snapping and weights',
            normalized_squared_weight_sum=independent_factor,
            production_constants=correlations, fitting=fitting, holdout=validation,
            stages=stage_report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
        print(json.dumps(report, indent=2), flush=True)
    finally:
        for shader in shaders:
            shader.release()
        ctx.release()


if __name__ == '__main__':
    main()
