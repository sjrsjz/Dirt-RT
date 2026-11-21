"""Read-only audit of Dirt RT's first diffuse proposal; no decoder is used.

Executes the production sampler, first-bounce throughput, solar sampler and
MIS helpers on OpenGL. Visibility is fixed to one. Compare incident moments
against analytic hemisphere integrals and independent clipped-cap quadrature.
The frame's RNG/blue-noise correlations, later transport and clamping are
outside this audit.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import math
import re

import moderngl
import numpy as np
from scipy.integrate import quad_vec

parser=argparse.ArgumentParser(description=__doc__)
ROOT = Path(__file__).resolve().parents[1]
parser.add_argument('--pack',type=Path,default=ROOT)
parser.add_argument('--label',default='current')
args=parser.parse_args()
PACK=args.pack.resolve()
OUT=(ROOT/'temp'/'guiding_pdf'/args.label).resolve()
if not OUT.is_relative_to((ROOT/'temp'/'guiding_pdf').resolve()):
    parser.error('label must remain under the audit directory')
OUT.mkdir(parents=True,exist_ok=True)
spec = importlib.util.spec_from_file_location('shader_compile', PACK/'tools/shader_compile.py')
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)


def function(path, signature):
    text = (PACK/path).read_text(encoding='utf-8-sig')
    start = text.index(signature)
    first = text.index('{', start)
    depth = 1
    end = first+1
    while depth:
        depth += (text[end] == '{')-(text[end] == '}')
        end += 1
    return text[start:end]


source = '#version 430 core\n#define MC_GL_NV_gpu_shader5 1\n'
source += compiler.expand(PACK/'shaders/lib/lighting/maxent.glsl')+'\n'
source += compiler.expand(PACK/'shaders/lib/rt/raytrace/types.glsl')+'\n'
source += '''
struct material {vec4 R;};
vec3 auditDraws;
int auditDraw;
float auditRandom() {return auditDraws[auditDraw++];}
#define getRandom auditRandom
'''
for signature in ('float primaryGuideMixturePdf(', 'bool sampleScreenGuide(',
                  'vec3 sampleDiffuseWithGuide('):
    source += function('shaders/lib/rt/raytrace/guiding.glsl', signature)+'\n'
source += function('shaders/lib/rt/raytrace/bounces.glsl', 'void handleFirstBounce_Diffuse(')
source += '''
uniform float auditCosRadius;
struct Payload {uvec4 data;};
Payload tmp_Payload;
float raycast(vec3 o, vec3 d, out vec3 hit, out vec3 next, bool inside, bool shadow) {
    hit=o; next=d; return -1.0;
}
vec4 sampleSkySunDisc(float altitude, vec3 direction, vec3 lightDir) {return vec4(1);}
vec3 payload_unpackShadow(uvec4 data) {return vec3(1);}
'''
for sig in ['float balanceHeuristic(', 'float sunSolidAngle(', 'float sunDirectionPdf(']:
    source += function('shaders/lib/rt/raytrace/bsdf.glsl',sig).replace('cosD_S','auditCosRadius')
source += function('shaders/lib/rt/raytrace/lighting.glsl', 'bool sampleDirectSun(').replace('cosD_S','auditCosRadius')
source += '''
layout(local_size_x=64) in;
struct InputState {vec4 continuation; vec4 solar;};
struct OutputState {vec4 directionPdf; vec4 weight; vec4 lightMoment; vec4 continuationSun;};
layout(std430,binding=0) readonly buffer Inputs {InputState inputs[];};
layout(std430,binding=1) writeonly buffer Outputs {OutputState outputs[];};
uniform vec3 auditAxis;
uniform float auditKappa;
uniform float auditProbability;
uniform vec3 auditSunAxis;
void main() {
    uint i=gl_GlobalInvocationID.x;
    vec4 random=inputs[i].continuation;
    auditDraws=vec3(random.z,inputs[i].solar.zw);
    auditDraw=0;
    vec3 ng=vec3(0,0,1), ns=vec3(-.984807753,0,.173648178);
    GuideInfo guide=emptyGuideInfo();
    guide.axis=auditAxis; guide.kappa=auditKappa; guide.prob=auditProbability;
    guide.lowerMass=maxent_guiding_lower_mass(guide.kappa,dot(guide.axis,ng));
    material surf; surf.R=vec4(0);
    LobeProbs lobes; lobes.P_diff=1;
    vec3 throughput,direction; float proposalPdf;
    handleFirstBounce_Diffuse(-ng,ns,ng,surf,lobes,guide,random.xy,
        throughput,direction,proposalPdf);
    outputs[i].directionPdf=vec4(direction,proposalPdf);
    outputs[i].weight=vec4(throughput.r,guide.lowerMass,
        dot(direction,ns),float(auditDraw==3));
    float discPdf=sunDirectionPdf(direction,-auditSunAxis);
    outputs[i].continuationSun=discPdf>0 && throughput.r>0
        ? vec4(direction,1)*throughput.r*balanceHeuristic(proposalPdf,discPdf)
        : vec4(0);
    vec3 sunWi,sunLi; float lightPdf;
    outputs[i].lightMoment=vec4(0);
    if (sampleDirectSun(vec3(0),ng,ng,-auditSunAxis,false,inputs[i].solar.xy,
            sunWi,sunLi,lightPdf)) {
        float q=primaryGuideMixturePdf(guide,1.0/(2.0*PI),sunWi);
        outputs[i].lightMoment=vec4(sunWi,1)*sunLi.r
            *balanceHeuristic(lightPdf,q)/lightPdf;
    }
}
'''
(OUT/'audit.comp').write_text(source,encoding='utf-8')


def cap_moments(axis, cosine_radius):
    axis=np.asarray(axis,dtype='f8')
    c=axis[2]
    q=math.sqrt(max(1-c*c,0))
    e=(np.array([0,0,1])-c*axis)/q if q>1e-10 else np.zeros(3)
    def integrand(mu):
        r=math.sqrt(max(1-mu*mu,0))
        if q*r<1e-12:
            gamma=math.pi if c*mu>0 else 0
        else:
            gamma=math.acos(np.clip(-c*mu/(q*r),-1,1))
        vector=axis*mu*(2*gamma)+e*r*(2*math.sin(gamma))
        return np.r_[vector,2*gamma]
    points=[q] if cosine_radius<q<1 else None
    return quad_vec(integrand,cosine_radius,1,epsabs=1e-11,epsrel=1e-10,points=points)[0]


ctx=moderngl.create_standalone_context(require=430)
program=ctx.compute_shader(source)
n=131072
rng=np.random.default_rng(0x50444626)
random=rng.random((n,2,4)).astype('f4')
inbuffer=ctx.buffer(random.tobytes())
outbuffer=ctx.buffer(reserve=n*4*16)
inbuffer.bind_to_storage_buffer(0)
outbuffer.bind_to_storage_buffer(1)
target_constant=np.array([0,0,math.pi,2*math.pi])
target_linear=np.array([.4*2*math.pi/3,.3*2*math.pi/3,
                        math.pi+.2*2*math.pi/3,2*math.pi+.2*math.pi])
scenarios=[
    (0,0,[.6,0,.8],[0,0,1],.2),
    (.75,0,[.6,0,.8],[0,0,1],.2),
    (.75,.02,[.6,0,.8],[0,0,1],.2),
    (.75,.2,[.6,0,.8],[0,0,1],.2),
    (.75,.7,[.6,0,.8],[0,0,1],.2),
    (.75,.95,[.6,0,.8],[0,0,1],.2),
    (.75,.998,[.6,0,.8],[0,0,1],.2),
    (.75,.999999,[.6,0,.8],[0,0,1],.2),
    (.999,.998,[.6,0,.8],[0,0,1],.2),
    (.75,.7,[.6,0,-.8],[0,0,1],.2),
    (.75,.999,[0,0,-1],[0,0,1],.2),
    (.75,.7,[.6,0,.8],[math.sqrt(1-.02**2),0,.02],.2),
    (.75,.7,[.6,0,.8],[math.sqrt(1-.02**2),0,-.02],.2),
    (.75,.95,[.6,0,.8],[.6,0,.8],.00465),
    (.75,.999999,[.6,0,.8],[.6,0,.8],.00465),
    (.75,.999,[.6,0,.8],[.6,0,.8],.00465),
    (.75,.9999,[.6,0,.8],[.6,0,.8],.00465),
    (.75,.99999,[.6,0,.8],[.6,0,.8],.00465),
]
report={'gpu':ctx.info['GL_RENDERER'],'driver':ctx.info['GL_VERSION'],
        'decoder_used':False,'samples_per_scenario':n,'scenarios':[],
        'scope':'production first-bounce and solar samplers; unit visibility; no runtime frame or later-path clamping'}
failures=[]
for index,(alpha,kappa,axis,sun,radius) in enumerate(scenarios):
    cosine=np.float32(math.cos(radius))
    for name,value in [('auditProbability',alpha),('auditKappa',kappa),
                       ('auditAxis',tuple(axis)),('auditSunAxis',tuple(sun)),
                       ('auditCosRadius',float(cosine))]:
        program[name].value=value
    program.run(n//64)
    ctx.memory_barrier()
    actual=np.frombuffer(outbuffer.read(),dtype='f4').reshape(n,4,4).astype('f8')
    assert np.isfinite(actual).all()
    directions=actual[:,0,:3]
    weight=actual[:,1,0]
    assert np.all(directions[:,2] > 0) and np.all(weight > 0)
    k=float(np.float32(kappa))
    beta=float(np.float32(alpha))
    t=k*axis[2]
    z=t/math.sqrt((1-k)*(1+k)+t*t)
    lower_mass=(1-z)**2*(2+z)/4
    np.testing.assert_allclose(actual[:,1,1],lower_mass,atol=2e-7)
    d=1-k+0.5*k*np.sum((directions-np.asarray(axis,dtype='f4'))**2,axis=1)
    sphere_pdf=((1-k)*(1+k))**2/(4*math.pi*d**3)
    expected_pdf=beta*sphere_pdf+(1-beta+beta*lower_mass)/(2*math.pi)
    np.testing.assert_allclose(actual[:,0,3],expected_pdf,rtol=2e-5,atol=2e-7)
    fallback_fraction=float(actual[:,1,3].mean())
    expected_fallback=beta*lower_mass
    fallback_se=math.sqrt(expected_fallback*(1-expected_fallback)/n)
    assert abs(fallback_fraction-expected_fallback) <= 6*fallback_se+1/n
    constant=np.c_[directions,np.ones(n)]*weight[:,None]
    linear=constant*(1+directions@np.array([.4,.3,.2]))[:,None]
    solar=actual[:,2,:]+actual[:,3,:]
    target_solar=cap_moments(sun,float(cosine))
    row={'alpha':alpha,'kappa':kappa,'axis':axis,'sun_axis':sun,'sun_radius':radius,
         'fallback_fraction':fallback_fraction, 'expected_fallback_fraction':expected_fallback,
         'accepted_shading_back_fraction':float(np.mean((actual[:,1,2]<0)&(weight>0)))}
    for name,values,target in [('constant',constant,target_constant),
                                ('linear',linear,target_linear),('solar_mis',solar,target_solar)]:
        mean=values.mean(axis=0)
        se=values.std(axis=0,ddof=1)/math.sqrt(n)
        # Solar cap boundary is evaluated in FP32 in production. Avoid
        # asserting a finer angular accuracy than its cosine can represent.
        numerical_floor=2e-5 if name!='solar_mis' else 5e-4*np.max(np.abs(target))
        passed=bool(np.all(np.abs(mean-target)<=6*se+numerical_floor))
        row[name]={'mean':mean.tolist(),'reference':target.tolist(),
                   'standard_error':se.tolist(),'pass':passed}
        if not passed:
            failures.append([index,name])
    report['scenarios'].append(row)
report['failures']=failures
(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'gpu':report['gpu'],'scenarios':len(scenarios),
                  'sample_count':n*len(scenarios),'failures':failures,
                  'report':str(OUT/'report.json')},indent=2),flush=True)
raise SystemExit(bool(failures))
