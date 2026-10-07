"""GPU checks and optional paired timing for the four-pass separable gate.

Verify the production chain against a scalar convolution/variance reference,
static frame invariance, and vertical/diagonal/thin geometry discontinuities.
Benchmark full gate chains on identical synthetic fields, excluding setup.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import struct

import moderngl
import numpy as np
import audit_post_pipeline as audit

ROOT=Path(__file__).resolve().parents[1]
TREE=ROOT/'shaders'


class GateChain:
    def __init__(self,ctx,tree,width,height,linear=False):
        self.ctx,self.width,self.height=ctx,width,height
        self.state=audit.frame_state(width,height)
        self.frame=ctx.buffer(self.state)
        self.textures={i:ctx.texture((width,height),4,dtype='u4') for i in (3,4,5)}
        self.entries=audit.denoiser_entries(tree,51,53)
        defines={'DENOISER_SPATIAL_PHI_LUMINANCE':'0.0'} if linear else None
        sources=[audit.gl_source(tree,entry,defines) for entry in self.entries]
        self.source_hashes={entry:hashlib.sha256(source.encode()).hexdigest()
            for entry,source in zip(self.entries,sources)}
        self.shaders=[ctx.compute_shader(source) for source in sources]
        self.seed=int(next(name[-1] for name in self.shaders[0] if name in ('colortex4','colortex5')))
        source=audit.gl_source(tree,self.entries[0])
        source=re.sub(r'void\s+main\s*\(\s*\)','void unusedGateMain()',source)
        source+=r"""
layout(binding=6,rgba32ui) uniform writeonly uimage2D fixtureGeometry;
layout(binding=7,rgba32ui) uniform writeonly uimage2D fixtureSignal;
uniform int fixtureMode;
void main() {
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(uvec2(p),resolution_global)))return;
    ivec2 middle=ivec2(resolution_global/2u);
    bool bright=false;
    if(fixtureMode==2)bright=p.x>=middle.x;
    if(fixtureMode==3)bright=p.x+p.y>=middle.x+middle.y;
    if(fixtureMode==4)bright=p.x==middle.x;
    vec3 n=decodeNormalU(encodeNormalU(vec3(0,0,1)));
    vec3 ray=reconstructPrimaryRay(uvec2(p));
    float distance=(bright?15.0:5.0)/(-dot(n,ray));
    imageStore(fixtureGeometry,p,uvec4(floatBitsToUint(distance),
        encodeNormalU(n),0u,packHalf2x16(vec2(1,1))));
    float energy=bright?20.0:2.0;
    if(fixtureMode==1)energy=all(equal(p,middle))?256.0:0.0;
    DenoiserMaxEntSignal signal;
    signal.maxEntY=vec4(0,0,0.5*energy,energy);
    signal.CoCg=vec2(1);signal.standardDeviation=1;
    signal.virtualDistance=0;
    imageStore(fixtureSignal,p,denoiserPackMaxEntSignal(signal));
}
"""
        self.setup=ctx.compute_shader(source)
        self.final=None

    def prepare(self,mode=0,frame_id=0):
        struct.pack_into('i',self.state,348,frame_id)
        self.frame.write(self.state);self.frame.bind_to_storage_buffer(1)
        self.textures[3].bind_to_image(6,read=False,write=True)
        self.textures[self.seed].bind_to_image(7,read=False,write=True)
        self.setup['fixtureMode'].value=mode
        self.setup.run((self.width+7)//8,(self.height+7)//8)
        self.ctx.memory_barrier()

    def run(self,capture=False):
        self.frame.bind_to_storage_buffer(1)
        values=[]
        for shader in self.shaders:
            for i,texture in self.textures.items():
                sampler,target=f'colortex{i}',f'colorimg{i}'
                if sampler in shader:
                    shader[sampler].value=i;texture.use(i)
                if target in shader:
                    texture.bind_to_image(i,read=False,write=True);self.final=i
            shader.run((self.width+7)//8,(self.height+7)//8)
            self.ctx.memory_barrier(0x2028)
            if capture:
                values.append(np.frombuffer(self.textures[self.final].read(),dtype='<f2')
                    .reshape(self.height,self.width,8).astype('f4'))
        return values

    def release(self):
        for resource in [*self.shaders,self.setup,self.frame,*self.textures.values()]:resource.release()


def correctness(ctx,report):
    width=height=169
    chain=GateChain(ctx,TREE,width,height,linear=True)
    interior=np.s_[40:-40,40:-40]
    try:
        chain.prepare();values=chain.run(capture=True)
        ratios=[]
        for value,stage in zip(values,report['stages']):
            variance=value[...,6][interior]**2
            expected=stage['exact_variance']
            np.testing.assert_allclose(variance,expected,rtol=.004)
            np.testing.assert_array_equal(value[...,4:6],np.ones((height,width,2)))
            ratios.append(float(np.mean(variance)/expected))
        chain.prepare(mode=1);values=chain.run(capture=True)
        reference=np.zeros((height,width));reference[height//2,width//2]=256.
        for value,stage in zip(values,report['stages']):
            offsets=np.array(stage['offsets']);weights=np.array(stage['weights'])
            axis=1 if np.any(offsets[:,0]) else 0
            stride=int(np.max(np.abs(offsets))//4)
            kernel=np.zeros(8*stride+1);kernel[np.arange(9)*stride]=weights
            reference=np.apply_along_axis(lambda row:np.convolve(row,kernel,mode='same'),axis,reference)
            np.testing.assert_allclose(value[...,3][interior],reference[interior],rtol=.004,atol=2e-5)
        impulse=values[-1][...,3].copy()
        assert np.count_nonzero(impulse)==report['final_dense_support_pixels']
        shape=[]
        for axis,kernel in enumerate(report['composite_axis_kernels']):
            marginal=impulse.sum(axis=axis,dtype='f8')
            center=(width if axis==0 else height)//2
            outward=marginal[center:]
            assert np.all(np.diff(outward)<=0), 'GPU impulse has comb lobes'
            stride=kernel['stride']
            positions=np.arange(len(marginal))-center
            phases=np.array([marginal[positions%stride==i].sum() for i in range(stride)])
            phases/=phases.sum()
            np.testing.assert_allclose(phases,1./stride,rtol=.002)
            shape.append(dict(axis='xy'[axis],monotone_from_center=True,
                phase_weights=phases.tolist(),phase_weight_ratio=float(phases.max()/phases.min())))
        chain.prepare(mode=1,frame_id=2147483647);repeat=chain.run(capture=True)
        for a,b in zip(values,repeat):np.testing.assert_array_equal(a,b)
        return dict(unit_variance_predicted_over_reference=ratios,
            impulse_matches_independent_convolution=True,
            dense_impulse_pixels=int(np.count_nonzero(impulse)),frame_invariance='bitwise',
            composite_kernel_shape=shape)
    finally:chain.release()


def geometry_edges(ctx):
    chain=GateChain(ctx,TREE,97,97)
    rows=[]
    try:
        y,x=np.indices((97,97))
        for mode,bright,label in ((2,x>=48,'vertical'),(3,x+y>=96,'diagonal'),(4,x==48,'one-pixel strip')):
            chain.prepare(mode);values=chain.run(capture=True)
            expected=np.where(bright,20.,2.)
            for value in values:
                assert np.isfinite(value).all()
                np.testing.assert_array_equal(value[...,3],expected)
            rows.append(dict(edge=label,mean_leakage=0.))
        return rows
    finally:chain.release()


def benchmark(ctx,baseline,width,height):
    chains=[GateChain(ctx,tree,width,height) for tree in (baseline,TREE)]
    try:
        rows=[]
        for mode,label in ((0,'homogeneous'),(3,'diagonal geometry edge')):
            prepares=[lambda chain=chain:chain.prepare(mode) for chain in chains]
            timing=audit.timed_pair(ctx,[chain.run for chain in chains],trials=31,preparations=prepares)
            rows.append(dict(field=label,size=[width,height],
                chain_dispatches=[len(chain.entries) for chain in chains],**timing))
        for row in rows:
            row['source_hashes']=[chain.source_hashes for chain in chains]
        return rows
    finally:
        for chain in chains:chain.release()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path)
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    parser.add_argument('--output',type=Path,default=ROOT/'temp/gate_cross_grid_20261006/gpu.json')
    parser.add_argument('--kernel-report',type=Path,
        default=ROOT/'temp/gate_cross_grid_20261006/overlap.json')
    args=parser.parse_args()
    report=json.loads(args.kernel_report.read_text())
    ctx=moderngl.create_standalone_context(require=430)
    try:
        result=dict(gpu=ctx.info['GL_RENDERER'],correctness=correctness(ctx,report),geometry=geometry_edges(ctx))
        if args.baseline:result['synthetic_timing']=benchmark(ctx,args.baseline.resolve(),args.width,args.height)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
        summary={key:value for key,value in result.items() if key!='synthetic_timing'}
        if 'synthetic_timing' in result:
            summary['synthetic_timing']=[{key:value for key,value in row.items()
                if key not in ('paired_ms','source_hashes')} for row in result['synthetic_timing']]
        print(json.dumps(summary,indent=2),flush=True)
    finally:ctx.release()


if __name__=='__main__':main()
