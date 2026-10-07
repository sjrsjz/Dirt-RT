"""Audit four separable gate kernels using the actual GPU production taps.

Expand H1/V1/H4/V4 into raw-pixel weights and solve the recursive homogeneous
constant-correlation closure. Independent raw noise and fixed accepted weights
are explicit assumptions; adaptive rejection is outside this calibration.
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
ENTRIES = ('composite51.csh', 'composite52.csh', 'composite53.csh', 'composite53_a.csh')


def tap_shader(ctx, entry):
    source = audit.gl_source(TREE, entry)
    source = re.sub(r'void\s+main\s*\(\s*\)', 'void unusedGateMain()', source)
    source += r"""
layout(std430, binding=7) buffer GateTaps { vec4 values[]; } gateTaps;
void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(uvec2(pixel), resolution_global))) return;
    uint index = uint(pixel.y) * resolution_global.x + uint(pixel.x);
    for (int tap = -4; tap <= 4; ++tap) {
        gateTaps.values[9u * index + uint(tap + 4)] = vec4(
            denoiserGateKernelOffset(tap), denoiserGateKernelWeight(tap), 0.0);
    }
}
"""
    return ctx.compute_shader(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
        default=ROOT/'temp/gate_cross_grid_20261006/overlap.json')
    args = parser.parse_args()
    ctx = moderngl.create_standalone_context(require=430)
    shaders, resources = [], []
    try:
        shaders = [tap_shader(ctx, entry) for entry in ENTRIES]
        width, height = 17, 19
        state = audit.frame_state(width, height)
        frame = ctx.buffer(state)
        dst = ctx.buffer(reserve=width*height*9*16)
        resources = [frame, dst]
        frame.bind_to_storage_buffer(1)
        dst.bind_to_storage_buffer(7)
        kernels = []
        for shader in shaders:
            reference = None
            for frame_id in (0, 1, 2147483647):
                struct.pack_into('i', state, 348, frame_id)
                frame.write(state)
                shader.run((width+7)//8, (height+7)//8)
                ctx.memory_barrier()
                values = np.frombuffer(dst.read(), dtype='f4').reshape(height,width,9,4)
                np.testing.assert_array_equal(values,
                    np.broadcast_to(values[0,0],values.shape))
                if reference is not None:
                    np.testing.assert_array_equal(values[0,0],reference)
                reference = values[0,0].copy()
            weights = reference[:,2].astype('f8')
            np.testing.assert_allclose(weights,
                np.array([1,3,6,9,10,9,6,3,1])/10.,rtol=1e-6)
            np.testing.assert_array_equal(reference[4,:2],[0,0])
            kernels.append((reference[:,:2].astype(int), weights/weights.sum()))

        @lru_cache(maxsize=None)
        def expanded(stage,x,y):
            offsets, weights = kernels[stage]
            output = defaultdict(float)
            for (dx,dy),weight in zip(offsets,weights):
                if stage == 0:
                    output[x+int(dx),y+int(dy)] += weight
                else:
                    for raw,value in expanded(stage-1,x+int(dx),y+int(dy)).items():
                        output[raw] += weight*value
            return dict(output)

        correlations, rows, previous = [], [], 1.
        for stage,(offsets,weights) in enumerate(kernels):
            raw = expanded(stage,0,0)
            assert abs(sum(raw.values())-1.) < 1e-12
            exact = sum(w*w for w in raw.values())
            independent_factor = float(weights@weights)
            rho = (exact/previous-independent_factor)/(1-independent_factor)
            assert -1e-12 <= rho <= 1.
            rho = max(rho,0.)
            prediction = previous*(independent_factor+rho*(1-independent_factor))
            assert abs(prediction-exact) < 1e-12
            if stage < 2: assert rho < 1e-12
            correlations.append(rho)
            rows.append(dict(stage=stage,entry=ENTRIES[stage],
                offsets=offsets.tolist(),weights=weights.tolist(),
                correlation=rho,exact_variance=exact,predicted_variance=prediction,
                raw_pixel_support=len(raw)))
            previous=exact
        raw = expanded(3,0,0)
        radius = math.sqrt(sum(w*(x*x+y*y) for (x,y),w in raw.items()))
        span = [min(x for x,y in raw),max(x for x,y in raw),
                min(y for x,y in raw),max(y for x,y in raw)]
        assert len(raw)==(span[1]-span[0]+1)*(span[3]-span[2]+1)
        shape=[]
        for axis in (0,1):
            marginal=defaultdict(float)
            for pixel,weight in raw.items():marginal[pixel[axis]]+=weight
            positions=sorted(marginal)
            values=np.array([marginal[p] for p in positions])
            outward=np.array([marginal[p] for p in positions if p>=0])
            assert np.all(np.diff(outward)<=1e-12), 'comb lobes in composite kernel'
            stride=int(np.max(np.abs(kernels[axis+2][0]))//4)
            phase=[sum(w for p,w in marginal.items() if p%stride==i)
                for i in range(stride)]
            np.testing.assert_allclose(phase,1./stride,rtol=1e-6)
            shape.append(dict(axis='xy'[axis],positions=positions,weights=values.tolist(),
                monotone_from_center=True,stride=stride,phase_weights=phase,
                phase_weight_ratio=max(phase)/min(phase)))
        report = dict(gpu=ctx.info['GL_RENDERER'],
            model='homogeneous, fixed accepted weights, independent raw unit variance',
            schedule='H1/V1/H4/V4, box-convolution kernel, nine taps per pass',
            tap_source='production GPU offsets and box-convolution weights',
            position_and_frame_invariance='passed: all pixels, frames 0/1/2147483647',
            production_constants=correlations,stages=rows,
            final_rms_radius=radius,final_support_bounds=span,
            final_dense_support_pixels=len(raw),effective_samples=1./previous,
            composite_axis_kernels=shape)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
        print(json.dumps(report,indent=2),flush=True)
    finally:
        for resource in [*shaders,*resources]: resource.release()
        ctx.release()


if __name__=='__main__': main()
