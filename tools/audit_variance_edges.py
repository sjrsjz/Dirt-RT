"""Deterministic two-surface counterexample for the observation-variance pool.

Each pixel has an invariant directional atom: R and R*u are constant over
time, so its Monte Carlo variance is exactly zero. Surface/light boundaries
must not turn that spatial change of mean into temporal noise.
"""
from pathlib import Path
import argparse
import json
import re
import shutil

import moderngl
import numpy as np

import audit_post_pipeline as audit

ROOT = Path(__file__).resolve().parents[1]


def run_case(ctx, tree, width, height, depth_step, dark_energy, noisy=False,
             history_samples=32., bright_patch=False):
    stride = ((width+7)//8)*((height+7)//8)*64
    frame = ctx.buffer(audit.frame_state(width,height))
    buffers = {binding:ctx.buffer(reserve=stride*16*planes)
               for binding,planes in ((0,6),(2,8),(6,2))}
    textures = {i:ctx.texture((width,height),4,dtype='u4') for i in (3,4,5)}
    source = audit.gl_source(tree,'composite50.csh')
    setup_source = re.sub(r'\bvoid main\s*\(\s*\)', 'void unusedPrepare()',source)
    setup_source += '''
uniform float fixtureDepthStep;
uniform float fixtureDarkEnergy;
uniform float fixtureNoise;
uniform float fixtureHistorySamples;
uniform bool fixtureBrightPatch;
void main() {
    uvec2 p=gl_GlobalInvocationID.xy;
    if(any(greaterThanEqual(p,resolution_global)))return;
    bool bright=p.x>=resolution_global.x/2u;
    if(fixtureBrightPatch)bright=all(lessThanEqual(abs(ivec2(p)-ivec2(resolution_global/2u)),ivec2(1)));
    float energy=bright?32000.0:fixtureDarkEnergy;
    vec3 ray=reconstructPrimaryRay(p);
    float depth=(3.0+(bright?fixtureDepthStep:0.0))/(-ray.z);
    vec3 normal=vec3(0,0,1);
    MaxEntEncoding raw;
    raw.maxEntY=vec4(0,0,energy,energy);raw.CoCg=vec2(0);
    geomBuffer.data[addr(0u,p)]=uvec4(encodeNormalU(normal),0,encodeNormalU(normal),floatBitsToUint(depth));
    writeDiffuseSurface(p,normal,normal,depth,vec3(1),1.0,vec3(0),1.0);
    writeDiffuseLightRT(p,raw,energy);
    writeDiffuseSwap(p,raw,fixtureHistorySamples,energy*sqrt(1.0+fixtureNoise));
    writeDiffuseDenoisedReprojection(p,raw.maxEntY,raw.CoCg,0.0,1.0,1.0);
}
'''
    setup = ctx.compute_shader(setup_source)
    shaders=[]
    try:
        frame.bind_to_storage_buffer(1)
        for binding,buffer in buffers.items():
            buffer.clear();buffer.bind_to_storage_buffer(binding)
        setup['fixtureDepthStep'].value=depth_step
        setup['fixtureDarkEnergy'].value=dark_energy
        setup['fixtureNoise'].value=.1 if noisy else 0.
        setup['fixtureHistorySamples'].value=history_samples
        setup['fixtureBrightPatch'].value=bright_patch
        setup.run((width+15)//16,(height+15)//16)
        ctx.memory_barrier()
        captured={}
        for entry in audit.denoiser_entries(tree,50,60):
            stage_name=entry.removeprefix('composite').removesuffix('.csh')
            stage=int(stage_name) if stage_name.isdigit() else stage_name
            shader=ctx.compute_shader(audit.gl_source(tree,entry))
            shaders.append(shader)
            writes=[]
            for i,texture in textures.items():
                sampler,target=f'colortex{i}',f'colorimg{i}'
                if sampler in shader:
                    shader[sampler].value=i;texture.use(i)
                if target in shader:
                    texture.bind_to_image(i,read=False,write=True);writes.append(i)
            gx,gy,_=audit.compute_group_size(shader)
            shader.run((width+gx-1)//gx,(height+gy-1)//gy)
            ctx.memory_barrier()
            for i in writes:
                if i != 3:
                    captured[stage]=np.frombuffer(textures[i].read(),dtype='<f2').reshape(height,width,8).astype('f4')
        boundary=width//2
        dark=np.s_[:,boundary-3:boundary]
        summary=[]
        for stage,value in captured.items():
            sigma=value[...,6]
            summary.append(dict(stage=stage,maximum_sigma=float(sigma.max()),
                dark_boundary_maximum_variance=float(np.maximum(sigma[dark],0).max()**2),
                positive_sigma_pixels=int(np.sum(sigma>0)),
                unknown_sigma_pixels=int(np.sum(sigma==-2))))
        return dict(size=[width,height],depth_step=depth_step,dark_energy=dark_energy,
                    noisy=noisy,history_samples=history_samples,
                    bright_patch=bright_patch,stages=summary),captured
    finally:
        for resource in [*shaders,setup,frame,*buffers.values(),*textures.values()]:
            resource.release()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree',type=Path,default=ROOT/'shaders')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'temp/variance_edge_20261006')
    parser.add_argument('--snapshot',action='store_true')
    parser.add_argument('--require-zero',action='store_true')
    args=parser.parse_args()
    output=args.output_dir.resolve();output.mkdir(parents=True,exist_ok=True)
    tree=args.tree.resolve()
    if args.snapshot:
        snapshot=output/'baseline_shaders'
        if not snapshot.exists():shutil.copytree(tree,snapshot)
    ctx=moderngl.create_standalone_context(require=430)
    try:
        rows=[]
        for width,height,step,energy,patch in ((129,97,0.,1.,False),(129,97,.03,0.,False),
                                      (129,97,.1,.001,False),(37,23,.03,.001,False),
                                      (129,97,.001,1.,True)):
            row,captured=run_case(ctx,tree,width,height,step,energy,bright_patch=patch)
            rows.append(row)
            name=f'{width}x{height}_step{step}_dark{energy}'
            if patch:name+='_patch'
            np.savez_compressed(output/f'{name}.npz',**{f'stage{k}':v for k,v in captured.items()})
            if args.require_zero:
                for stage,value in captured.items():
                    assert np.all(value[...,6]==0.),(stage,row)
        noisy_row,noisy_values=run_case(ctx,tree,129,97,.03,1.,noisy=True)
        rows.append(noisy_row)
        # Independent scalar variance oracle for each same-mean interior.
        # Current R equals the history mean, so adding it at beta=1/(N+1)
        # cancels the N+1 finite-sample correction exactly.
        for energy,region in ((1.,np.s_[:,4:50]),(32000.,np.s_[:,78:125])):
            rms=float(np.float16(energy*np.sqrt(1.1)))
            expected=(rms*rms-energy*energy)/(4*energy)
            actual=noisy_values[50][...,6][region]**2
            assert np.all(actual>0),('real variance discarded',energy)
            if args.require_zero:
                np.testing.assert_allclose(actual,expected,rtol=.003)
        for dark_energy in (1.,0.):
            cold_row,cold_values=run_case(ctx,tree,37,23,.03,dark_energy,history_samples=0.)
            rows.append(cold_row)
            # Pure single-observation warmup must still reconstruct a finite
            # noise proxy. In particular, a single black sample is not a
            # known-zero variance donor that can override this fallback.
            assert np.isfinite(cold_values[50]).all()
            assert np.any(cold_values[50][...,6]>0),'cold-start scatter removed'
        report=dict(gpu=ctx.info['GL_RENDERER'],tree=str(tree),
                    oracle='For deterministic cases with history, per-pixel atoms are constant: true MC variance is zero.',
                    cases=rows)
        (output/'edges.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(json.dumps(dict(gpu=report['gpu'],cases=[dict(
            size=row['size'],step=row['depth_step'],dark=row['dark_energy'],
            noisy=row['noisy'],history_samples=row['history_samples'],patch=row['bright_patch'],
            prepared_max_variance=row['stages'][0]['maximum_sigma']**2,
            filtered_max_variance=row['stages'][-1]['maximum_sigma']**2) for row in rows],
            report=str(output/'edges.json')),indent=2),flush=True)
    finally:
        ctx.release()


if __name__=='__main__':main()
