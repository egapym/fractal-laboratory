import { executeUniversalJob,prepareUniversalJob,universalPageCapacity,prepareExperimentalUniversalGpu,practicalUniversalAdmission,makeUniversalGpuClient } from '../buddhabrotUniversalGpu.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { fixedEscapeCheck } from '../customFixedMath.mjs'
import { createDeepTrajectory } from '../buddhabrotDeepZoom.mjs'
import { getBuddhabrotProjection } from '../buddhabrotProjection.mjs'
import { mixBuddhabrotSampleWord as mix } from '../buddhabrotSampling.mjs'
import { fromNumber } from '../fxp.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { BuddhabrotRunner } from '../buddhabrot.mjs'
import { mapBuddhabrotFrame } from '../buddhabrotCpuColorMap.mjs'
import { integerShader,SCRATCH_SLOTS } from '../buddhabrotUniversalGpuIntegers.mjs'
import { benchmarkZoomText, assertBenchmarkFixedZoom, assertBenchmarkFixedCenter } from './renderPerformanceBrowser.mjs'

const assert=(ok,message)=>{if(!ok)throw Error(message)}
const fixed=(n,scale)=>({bigInt:String(n),scale})
const seed=0x13579268
function makeCase(name,formula,power,{center=[0,0],maxIter=16,count=4,mode='buddha',julia=false,juliaC=center,samplingRadius,escapeRadius=4,pan=false,scaleBonus=68,limbs}={}) {
  const p=Math.ceil(power*Math.log2(10))+scaleBonus,u=1n<<BigInt(p),zoom=10n**BigInt(power)
  const position=center.map(v=>fromNumber(v,p).bigInt)
  if(pan){position[0]+=u/(3n*zoom);position[1]-=u/(7n*zoom);}
  const view={center:position.map(n=>fixed(n,p)),zoom:fixed(zoom*u,p)}
  const opts={width:65,height:47,center:{x:center[0],y:center[1]},zoom:10**power,fixedView:view,
    iterationFunction:formula,fractalType:julia?'julia-custom':'custom',mode,maxIter,escapeRadius,
    z0Real:0,z0Imag:0,juliaComponents:'both',z0Components:'both'}
  if(julia)opts.juliaFixed=juliaC.map(v=>fromNumber(v,p).toJSON())
  if(samplingRadius)opts.samplingRadius=samplingRadius
  assertBenchmarkFixedZoom(view.zoom, `1e${power}`)
  return {name,opts,count,limbs,power}
}
const cases=[
  makeCase('moving polynomial','z^3+c',21,{center:[0.7,-0.21],maxIter:16}),
  makeCase('quadratic rounding','z^2+c',21,{center:[0.5,-0.5],maxIter:24}),
  makeCase('dynamic history','2*z+c+0.25*zDelay(n/2)',100,{pan:true,maxIter:360,count:4}),
  makeCase('vm ring history','0.5*z+c+0.25*zDelay(2)',100,{pan:true,maxIter:360,count:2,mode:'antibuddha'}),
  makeCase('spatial history','0.5*z+c+0.25*zAt(Re(z)+1)',100,{pan:true,maxIter:12,mode:'antibuddha'}),
  makeCase('nested division','2*z+sin(z/(2+z))+c',100,{center:[0.3,-0.12],maxIter:16,count:2}),
  makeCase('moving division 500','2*z+z/(2+z)+c',500,{center:[0.3,-0.12],maxIter:12,count:2}),
  makeCase('quantized high-order exp','2*z+(exp(z+c)-1-(z+c))',100,{maxIter:20,mode:'antibuddha'}),
  makeCase('branch and local','let(w,z+c,iflt(Re(w),0,conj(w)*w+c,w/(2+w)))',21,{center:[-0.21,-0.3],maxIter:12,mode:'antibuddha'}),
  makeCase('convergence','converge(z+c,(2/3)*z+1/(3*z^2),z^3-1,1e-5)',21,{center:[0.7,-0.32],maxIter:16,count:2}),
  makeCase('nonanalytic fold','(|Re(z)|-i*|Im(z)|)^2+c',21,{center:[0.1,-0.5],maxIter:32,mode:'antibuddha'}),
  makeCase('transcendental Julia','0.3*exp(z)+0.5*sin(z)+c',21,{center:[0.1,-0.2],julia:true,juliaC:[0.25,-0.1],mode:'antibuddha',maxIter:8,count:2}),
  makeCase('log sqrt Julia','sqrt(z+2)+0.1*log(z+2)+c',21,{center:[0.1,-0.2],julia:true,juliaC:[-0.4,-0.1],mode:'antibuddha',maxIter:6,count:2}),
  makeCase('vm general imaginary fold','(Re(z)-i*|Im(z)|)^2+c',100,{center:[-0.25,-0.17],maxIter:6,count:3,mode:'antibuddha'}),
  makeCase('initial disk','2*z+0.5*c',21,{samplingRadius:4,center:[0,0],maxIter:12,count:6}),
  makeCase('vm dynamic sum','z+sum(k,iflt(Re(c),0,-2,1),n+2,k*c)',100,{maxIter:4,count:2,mode:'antibuddha'}),
  makeCase('vm prod','z+prod(k,1,n+2,1+k*c)-1',21,{center:[0.01,-0.01],maxIter:3,count:2,mode:'antibuddha'}),
  makeCase('vm nested loops','sum(k,1,2,prod(j,1,k,z+c*j))+c',100,{maxIter:3,count:2,mode:'antibuddha'}),
  makeCase('vm iterate','iterate(k,w,n+2,z,w/2+c)+c',21,{center:[0.1,-0.07],maxIter:4,count:2,mode:'antibuddha'}),
  makeCase('vm iterateuntil','iterateuntil(k,w,5,z,0.01,w/2+c)',21,{center:[0.1,-0.07],maxIter:4,count:2,mode:'antibuddha'}),
  makeCase('vm series','0.1*series(k,z+c,n+2,1/(k+1))+c',21,{center:[0.1,-0.07],maxIter:3,count:2,mode:'antibuddha'}),
  makeCase('vm series slope','0.1*seriesslope(k,n+2,z+c,1,z+c,c)+c',21,{center:[0.1,-0.07],maxIter:3,count:2,mode:'antibuddha'}),
  makeCase('vm poly and def','def(f,w,poly(w,1,c,-0.1),0.2*f(z)+c)',21,{center:[0.1,-0.07],maxIter:3,count:2,mode:'antibuddha'}),
  makeCase('vm quadrature 4','integral(t,0,z+c,1,4,t*t+1)',21,{center:[0.1,-0.07],maxIter:2,count:2,mode:'antibuddha'}),
  makeCase('vm quadrature 24','integral(t,z,z+c,1,24,t*t+1)',21,{center:[0.1,-0.07],maxIter:2,count:2,mode:'antibuddha'}),
  makeCase('vm index error','z+sum(k,0,1.5,k*c)',21,{center:[0.1,-0.07],maxIter:2,count:2}),
  makeCase('vm nested budget error','sum(k,1,256,sum(j,1,256,j*c))',21,{maxIter:1,count:1}),
  makeCase('vm gamma positive','0.1*(z+c)!+c',21,{center:[0.12,-0.09],maxIter:2,count:2,mode:'antibuddha'}),
  makeCase('vm gamma reflection','0.01*(z+c-2.2)!+c',21,{center:[0.12,-0.09],maxIter:2,count:1,mode:'antibuddha'}),
  makeCase('vm zeta positive','0.1*zeta(z+c+2)+c',21,{center:[0.12,-0.09],maxIter:2,count:2,mode:'antibuddha'}),
  makeCase('vm zeta reflection','0.1*zeta(z+c-1.5)+c',21,{center:[0.12,-0.09],maxIter:2,count:1,mode:'antibuddha'}),
  makeCase('vm zeta high reflection','0.1*zeta(z+c-1.5+24*i)+c',21,{center:[0.12,-0.09],maxIter:2,count:1,mode:'antibuddha'}),
  makeCase('vm zeta low reflection','0.1*zeta(z+c-1.5-24*i)+c',21,{center:[0.12,-0.09],maxIter:2,count:1,mode:'antibuddha'}),
  makeCase('vm zeta special zero','zeta(-2)+c',100,{maxIter:2,count:1,mode:'antibuddha'}),
  makeCase('vm zeta pole','zeta(1)+c',21,{maxIter:1,count:1}),
  makeCase('vm gamma pole','(-1)!+c',21,{maxIter:1,count:1}),
  makeCase('vm zeta deep','0.1*zeta(z+c+2)+c',100,{center:[0.12,-0.09],maxIter:1,count:1,mode:'antibuddha'}),
  makeCase('vm small real division','z/3+sin(c)/(-2)+c',100,{maxIter:5,count:3,center:[0.13,-0.08],mode:'antibuddha'}),
  makeCase('vm imaginary division','z/(2*i)+c',100,{maxIter:6,count:3,center:[0.13,-0.08],mode:'antibuddha'}),
  makeCase('vm guarded small division','z+0.000000000000000000001/(Re(c)+0.000000000000001)',100,{maxIter:3,count:3,mode:'antibuddha'}),
  makeCase('vm invariant lazy branch','iflt(n,2,c,z+sin(c)+log(0))',21,{center:[0.1,-0.07],maxIter:2,count:3,mode:'antibuddha'}),
  makeCase('vm invariant repeated c','0.5*z+sin(c)+exp(c)/10+sin(c)',100,{center:[0.1,-0.07],maxIter:8,count:3,mode:'antibuddha'}),
  makeCase('vm invariant selected pole','iflt(n,2,c,z+sin(c)+log(0))',21,{center:[0.1,-0.07],maxIter:3,count:3}),
  makeCase('vm ordinary polynomial 500','z^3+c*(1+n/1024)',500,{center:[0,0],maxIter:4,count:3,mode:'antibuddha'}),
  makeCase('vm branch 350','iflt(n,2,z^3+c*(1+n/1024),z^3-c*(1+n/1024))',350,{center:[0,0],maxIter:4,count:3,mode:'antibuddha'}),
  makeCase('signed dyadic and n table','(-3/8)*z+c*(1+n/1024)',100,{center:[0,0],maxIter:32,count:4,mode:'antibuddha'}),
  makeCase('dyadic left shift','2048*z+c',350,{center:[0,0],maxIter:32,count:4,mode:'antibuddha'}),
  makeCase('dyadic carry and fallback','65535*z+65537*c',100,{center:[0,0],maxIter:20,count:4,mode:'antibuddha'}),
  makeCase('lazy n table pole','iflt(n,4,c,z+1/(n-3))',100,{maxIter:16,count:2,mode:'antibuddha'}),
  makeCase('iteration-only non-dyadic table','z+c+0.001*(n*n/3)',100,{maxIter:16,count:3,mode:'antibuddha'}),
  makeCase('generic integer powers','0.1*(z^0+z^1+z^3+z^5+(z+2)^(-3))+c',21,{center:[0.13,-0.08],maxIter:12,count:3,mode:'antibuddha'}),
  makeCase('shared iteration predicate','iflt(n/3,5.5,z^3+c,z^3-c)',100,{center:[0,0],maxIter:32,count:3,mode:'antibuddha'}),
  makeCase('small register signed division','z/3-0.375*z+c*(1+n/1024)',100,{maxIter:48,count:4,mode:'antibuddha'}),
  makeCase('small register capacity retry','iflt(Re(c),0,0.5*z+c,16*z+c)',100,{maxIter:240,count:8,mode:'antibuddha'}),
  makeCase('small register Buddha acceptance','iflt(Re(c),0,0.5*z+c,16*z+c)',100,{maxIter:240,count:8,mode:'buddha'}),
  makeCase('small register near edge','iflt(Re(c),0,z/3+c,0.75*z+c)',100,{center:[2**-275,-(2**-276)],maxIter:12,count:4,mode:'antibuddha'}),
  makeCase('small register nonautonomous branch','iflt(n,128,z^3+c*(1+n/1024),z^3-c*(1+n/1024))',100,{maxIter:256,count:1,mode:'antibuddha'}),
  makeCase('capacity retry','z/(2+z)+c',100,{center:[0.1,-0.2],mode:'antibuddha',maxIter:8,count:2,limbs:60}),
]
function oracle(job,sample) {
  const {opts,precision,variant,convergence,projection,julia}=job
  const {evaluate,math}=fixedFormula(opts.iterationFunction,precision)
  const {unit,abs,mul,literal}=math, bits=BigInt(precision)
  const radius=convergence?null:abs(literal(opts.escapeRadius??4)),escape=fixedEscapeCheck(radius),limit=literal(1e20)
  const outside=([x,y])=>abs(x)>=limit||abs(y)>=limit||escape(x,y)
  const f={z:sample.slice(2),c:sample.slice(0,2),n:0,history:[]}
  const visits=[], anti=opts.mode==='antibuddha'
  function point(z) {
    let [x,y]=z
    if(!projection.identity) {
      const [xx,xy,yx,yy,tx,ty]=[projection.xx,projection.xy,projection.yx,projection.yy,projection.tx,projection.ty].map(literal)
      ;[x,y]=[mul(xx,x)+mul(xy,y)+tx,mul(yx,x)+mul(yy,y)+ty]
    }
    const fixed=v=>BigInt(v.bigInt) << BigInt(precision-v.scale)
    const [a,b]=opts.fixedView.center.map(fixed)
    const scale=fixed(opts.fixedView.zoom)*BigInt(opts.width), span=4n*unit*unit
    const u=span*BigInt(opts.width)/2n+(x-a)*scale
    const v=span*BigInt(opts.height)/2n-(y+b)*scale
    visits.push({z,pixel:[u<0n||u>=span*BigInt(opts.width)?-1:Number(u/span),v<0n||v>=span*BigInt(opts.height)?-1:Number(v/span)]})
  }
  if(outside(f.z))return {keep:false,visits}
  if(julia)point(f.z)
  let escaped=false
  for(;f.n<opts.maxIter;f.n++){
    let z
    if(variant) {
      const [x,y]=f.z
      const xy=variant==='mandelbrot'?(2n*x*y)>>bits:
        variant==='tricorn'?((x*-y)>>bits)*2n:
        variant==='burning_ship'?(2n*abs(x)*abs(y))>>bits:-((2n*abs(x)*abs(y))>>bits)
      z=[(x*x>>bits)-(y*y>>bits)+f.c[0],xy+f.c[1]]
    }else z=evaluate(f)
    if(!z||outside(z)){escaped=true;break;}
    point(z);f.z=z
  }
  return {keep:escaped!==anti,visits}
}
function density(rows,width,height) {
  const out=new Uint32Array(width*height)
  for(const row of rows)if(row.keep)for(const {pixel:[x,y]}of row.visits)if(x>=0&&y>=0)out[y*width+x]++
  return out
}
// 生の整数除算をCPU BigIntと独立照合する。符号、正規化、商の過大推定、桁境界を含む。
export async function runDivisionOracleTests({shader=integerShader,count=256,limbs=128,rounds=3,operation='division'}={}){
  const adapter=await navigator.gpu?.requestAdapter(),device=await adapter?.requestDevice()
  if(!device)throw Error('WebGPU adapter unavailable')
  const stride=limbs+2,outputStride=stride+1,inputs=[]
  let state=0x827e94ab
  const word=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return state>>>0}
  function integer(bits){
    let n=1n<<BigInt(bits-1)
    for(let i=0;i<bits;i+=16)n|=BigInt(word()&65535)<<BigInt(i)
    return n&((1n<<BigInt(bits))-1n)
  }
  for(let k=0;k<count;k++){
    const bits=3+word()%((operation==='multiply'?limbs*8:limbs*16)-32),other=1+word()%(bits+1)
    let a=integer(bits),b=integer(other)
    if(k%7===0)b=1n<<BigInt(other-1)
    if(k%11===0)a=b-1n
    if(k%13===0)a=b*65535n+1n
    if(k%17===0)b=(1n<<BigInt(Math.min(16,other)))-1n
    if(operation==='multiply'&&k%5===0){a=(1n<<BigInt(bits))-1n;b=(1n<<BigInt(other))-1n;}
    if(k%2===0)a=-a;if(k%3===0)b=-b
    inputs.push([a,b])
  }
  const words=new Uint32Array(count*stride*2)
  function pack(offset,x){
    words[offset+1]=Number(x<0n);if(x<0n)x=-x
    let n=0;while(x){words[offset+2+n++]=Number(x&65535n);x>>=16n;}words[offset]=n
  }
  inputs.forEach(([a,b],i)=>{pack(i*stride*2,a);pack((i*2+1)*stride,b)})
  const code=shader(192,limbs)+`
@group(0) @binding(0) var<storage,read> data:array<u32>;
@group(0) @binding(1) var<storage,read_write> mem:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
fn getConst(i:u32)->B{return DATA_TAG|0u;}
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) id:vec3u){
  let lane=id.x;if(lane>=${count}u){return;}
  scratchStart=lane*${SCRATCH_SLOTS}u*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;fault=0u;
  let q=${operation==='multiply'?'mulRaw':'divRaw'}(DATA_TAG|(lane*2u*STRIDE),DATA_TAG|((lane*2u+1u)*STRIDE));
  let dst=lane*(STRIDE+1u);
  result[dst]=fault;result[dst+1u]=alen(q);result[dst+2u]=signB(q);
  for(var j=0u;j<alen(q);j++){result[dst+3u+j]=digit(q,j);}
}`
  const buffers=[]
  try{
    const module=device.createShaderModule({code}),info=await module.getCompilationInfo()
    if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join('\n'))
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}})
    const alloc=(size,usage)=>{const b=device.createBuffer({size,usage});buffers.push(b);return b}
    const input=alloc(words.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST)
    const memory=alloc(count*stride*SCRATCH_SLOTS*4,GPUBufferUsage.STORAGE)
    const output=alloc(count*outputStride*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC)
    const read=alloc(output.size,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST)
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[input,memory,output].map((buffer,binding)=>({binding,resource:{buffer}}))})
    device.queue.writeBuffer(input,0,words)
    const times=[]
    for(let r=0;r<=rounds;r++){
      const time=performance.now(),encoder=device.createCommandEncoder(),pass=encoder.beginComputePass()
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(count/32));pass.end()
      encoder.copyBufferToBuffer(output,0,read,0,output.size);device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ)
      const values=new Uint32Array(read.getMappedRange()).slice();read.unmap()
      if(r)times.push(performance.now()-time)
      for(const [i,[a,b]]of inputs.entries()){
        const k=i*outputStride,n=values[k+1];let raw=0n
        assert(values[k]===0&&n<=limbs,'division fault '+i+' '+values[k])
        for(let j=n;j>0;j--)raw=raw*65536n+BigInt(values[k+2+j])
        if(values[k+2])raw=-raw
        const expected=operation==='multiply'?a*b:a/b
        assert(raw===expected,operation+' result '+i+' '+raw+' vs '+expected)
      }
    }
    return {architecture:adapter.info.architecture,count,limbs,operation,times,median:[...times].sort((a,b)=>a-b)[Math.floor(times.length/2)],differences:0}
  }finally{for(const buffer of buffers)buffer.destroy();device.destroy()}
}
// 符号付き整数×1limb仮数の右方向丸めを、大きな桁・零・左シフトを含め独立BigIntと比較する。
export async function runDyadicOracleTests({count=256,limbs=64,rounds=3}={}){
  const adapter=await navigator.gpu?.requestAdapter(),device=await adapter?.requestDevice()
  if(!device)throw Error('WebGPU unavailable')
  const stride=limbs+2,width=stride+3,outStride=stride+1,words=new Uint32Array(count*width+stride),cases=[]
  let state=0x6147fa39
  const word=()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return state>>>0}
  for(let i=0;i<count;i++){
    const bits=1+word()%(limbs*16-96);let value=0n
    for(let k=0;k<bits;k+=16)value|=BigInt(word()&65535)<<BigInt(k)
    value&=(1n<<BigInt(bits))-1n
    if(i%7===0)value=(1n<<BigInt(bits))-1n;if(i%13===0)value=0n;if(i%2===0)value=-value
    const factor=i%11===0?0:i%5===0?65535:i%3===0?1:word()&65535
    const negative=i%4===0,shift=Number(word()%177)-48
    const expected=(value*BigInt(factor)*(negative?-1n:1n))>>BigInt(shift)
    cases.push(expected)
    const at=i*width;let v=value<0n?-value:value,n=0
    words[at+1]=Number(value<0n)
    while(v){words[at+2+n++]=Number(v&65535n);v>>=16n}words[at]=n
    words[at+stride]=factor;words[at+stride+1]=Number(negative);words[at+stride+2]=shift>>>0
  }
  const code=integerShader(192,limbs)+`
@group(0) @binding(0) var<storage,read> data:array<u32>;
@group(0) @binding(1) var<storage,read_write> mem:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
fn getConst(i:u32)->B{return DATA_TAG|${count*width}u;}
@compute @workgroup_size(32) fn main(@builtin(global_invocation_id) id:vec3u){
 let lane=id.x;if(lane>=${count}u){return;}
 scratchStart=lane*${SCRATCH_SLOTS}u*STRIDE;scratchEnd=scratchStart+${SCRATCH_SLOTS}u*STRIDE;sp=scratchStart;fault=0u;
 let at=lane*${width}u;
 let q=mulDyad(DATA_TAG|at,data[at+STRIDE],data[at+STRIDE+1u],bitcast<i32>(data[at+STRIDE+2u]));
 let out=lane*(STRIDE+1u);result[out]=fault;result[out+1u]=alen(q);result[out+2u]=signB(q);
 for(var k=0u;k<alen(q);k++){result[out+3u+k]=digit(q,k);}
}`
  const buffers=[]
  try{
    const shader=device.createShaderModule({code}),info=await shader.getCompilationInfo()
    if(info.messages.some(m=>m.type==='error'))throw Error(info.messages.map(m=>m.message).join('\n'))
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}})
    const alloc=(size,usage)=>{const b=device.createBuffer({size,usage});buffers.push(b);return b}
    const data=alloc(words.byteLength,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST),mem=alloc(count*stride*SCRATCH_SLOTS*4,GPUBufferUsage.STORAGE),out=alloc(count*outStride*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),read=alloc(out.size,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
    device.queue.writeBuffer(data,0,words)
    const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[data,mem,out].map((buffer,binding)=>({binding,resource:{buffer}}))}),times=[]
    for(let r=0;r<=rounds;r++){
      const t=performance.now(),encoder=device.createCommandEncoder(),pass=encoder.beginComputePass()
      pass.setPipeline(pipeline);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(count/32));pass.end()
      encoder.copyBufferToBuffer(out,0,read,0,out.size);device.queue.submit([encoder.finish()]);await read.mapAsync(GPUMapMode.READ)
      const values=new Uint32Array(read.getMappedRange()).slice();read.unmap();if(r)times.push(performance.now()-t)
      for(let i=0;i<count;i++){
        const k=i*outStride,n=values[k+1];assert(values[k]===0&&n<=limbs,'dyadic capacity '+i)
        let value=0n;for(let j=n;j>0;j--)value=value*65536n+BigInt(values[k+2+j])
        if(values[k+2])value=-value
        assert(value===cases[i],'dyadic signed floor '+i)
      }
    }
    return {architecture:adapter.info.architecture,count,limbs,times,differences:0}
  }finally{for(const b of buffers)b.destroy();device.destroy()}
}
export async function runUniversalSchedulingTests(){
  const adapter=await navigator.gpu.requestAdapter(),device=await adapter.requestDevice()
  try{
    const item=makeCase('schedule','iflt(Re(c),0,100,sum(k,1,256,k*c)+z)',21,{maxIter:2,count:2})
    const randoms=[[0.25,0.5],[0.75,0.5]],job=prepareUniversalJob(item.opts,randoms)
    let cancelled=false
    const partial=await executeUniversalJob(device,job,{split:'dynamic',stepsPerDispatch:4,chunkSweeps:1,onSlice:({states})=>{
      if(states[0]===4&&states[states.length/2]!==4)cancelled=true
    },cancelled:()=>cancelled})
    assert(cancelled&&partial.results[0]?.keep&&partial.pending.length===1&&partial.pending[0]===1&&partial.unresolved[0].status===4,'partial cancellation')
    const complete=await executeUniversalJob(device,job,{split:'dynamic',stepsPerDispatch:16,chunkSweeps:16})
    assert(!complete.pending.length&&complete.results[0].keep&&!complete.results[1].keep,'completed mixed lanes')
    // 履歴付きの同じ標本列を通常ページと一標本ページ、内部商一桁ずつ、投影のみの転送で照合。
    const history=makeCase('page','z/(2+z)+0.125*zDelay(n/2)+c',100,{maxIter:8,count:4,mode:'antibuddha'})
    const rs=[[0.1,0.3],[0.4,0.7],[0.7,0.2],[0.9,0.9]]
    const raw=prepareUniversalJob(history.opts,rs),compact=prepareUniversalJob(history.opts,rs,{rawVisits:false})
    const regular=await executeUniversalJob(device,raw,{split:'dynamic',batchSize:4})
    const pageLimit=universalPageCapacity(device,compact,96,'dynamic',4)
    // 同時2標本分のmemoryより小さく、定数+座標を保持できる容量を指定。
    const upper=Math.max(pageLimit.memoryBytes,pageLimit.constantBytes+4*(96+2)*4)
    const paged=await executeUniversalJob(device,compact,{split:'dynamic',batchSize:4,maxPageBytes:upper,divisionDigits:1,stepsPerDispatch:4,chunkSweeps:2,captureState:true})
    assert(!regular.pending.length&&!paged.pending.length&&paged.pages.length>=4,'paged capacity '+JSON.stringify(paged.pages))
    assert(regular.results.every((r,i)=>r.keep===paged.results[i].keep&&r.points.length===paged.results[i].points.length&&r.points.every((v,j)=>v===paged.results[i].points[j])),'paged points')
    const tooSmall=await executeUniversalJob(device,compact,{split:'dynamic',maxPageBytes:256})
    assert(tooSmall.attempts===0&&tooSmall.unresolved.every(r=>r.status===5)&&tooSmall.pending.length===rs.length,'resource limit')
    let disposed=0
    const primary={capacity:4,sparse:1,dispose(){disposed++},async compute(){throw Error('injected primary failure')}}
    const recovery=prepareExperimentalUniversalGpu(device,history.opts,primary,()=>false)
    const read=await recovery.compute(1,()=>rs[0])
    const points=new Int32Array(2*(history.opts.maxIter+1)),visible=new Uint32Array(history.opts.maxIter+2)
    const length=read(points,0,visible),expected=regular.results[0]
    assert(read.isUniversal(0)&&length===expected.points.length/2&&expected.points.every((v,j)=>v===points[j]),'primary failure recovery')
    recovery.dispose();assert(disposed===1,'primary release')

    return {architecture:adapter.info.architecture,cancelled:partial.unresolved,completedAfterCancellation:partial.results.filter(Boolean).length,primaryFailureRecovered:true,
      regular:regular.pages,paged:paged.pages,resourceLimit:tooSmall.unresolved,divisionDispatches:paged.results.map(r=>r.divisionDispatches),slices:paged.results.map(r=>r.slices),differences:0}
  }finally{device.destroy()}
}
export async function runUniversalThroughput({power=100,count=64,maxIter=4,formula='0.3*zeta(z+2)+c',rounds=3,center=[0.1,-0.07],batchSize=count,parallelZeta=true,zetaWorkers=16,chunkSweeps=32,stepsPerDispatch,divisionDigits,fuseZetaTail,tailChunk,fuseControl,workgroupSize,interleaved,compactRegisters=true,memoInvariant=true,fullStateReadback=false,targetSliceMs}={}){
  const adapter=await navigator.gpu.requestAdapter(),device=await adapter.requestDevice()
  try{
    const {opts}=makeCase('throughput',formula,power,{center,maxIter,count,mode:'antibuddha'})
    const randoms=Array.from({length:count},(_,i)=>{const x=mix(i^seed);return [x/2**32,mix(seed^x^0x9e3779b9)/2**32]})
    const prep=performance.now(),job=prepareUniversalJob(opts,randoms,{rawVisits:false,parallelZeta,fuseZetaTail,compactRegisters,memoInvariant}),prepMs=performance.now()-prep
    const deep=createDeepTrajectory({...opts,directOnly:true},getBuddhabrotProjection(formula,opts.fractalType))
    const points=new Int32Array((maxIter+1)*2)
    function runCpu(){return randoms.map(([x,y])=>{const n=deep(points,x,y,0,0);return points.slice(0,n*2)})}
    function compare(cpu,gpu){
      assert(!gpu.pending.length,'throughput unresolved '+JSON.stringify(gpu.rounds))
      assert(cpu.every((r,i)=>{
        const g=gpu.results[i];return !g.keep?r.length===0:r.length===g.points.length&&r.every((v,j)=>v===g.points[j])
      }),'throughput points')
    }
    const options={split:'dynamic',batchSize,chunkSweeps,zetaWorkers,stepsPerDispatch,divisionDigits,tailChunk,fuseControl,workgroupSize,interleaved,fullStateReadback,targetSliceMs},pairs=[]
    const start=performance.now(),cold=await executeUniversalJob(device,job,options),coldMs=performance.now()-start
    compare(runCpu(),cold)
    let a,b
    for(let r=0;r<rounds;r++){
      let cpuMs,gpuMs
      for(const backend of r%2?['gpu','cpu']:['cpu','gpu']){
        const t=performance.now()
        if(backend==='cpu'){a=runCpu();cpuMs=performance.now()-t}
        else{b=await executeUniversalJob(device,job,options);gpuMs=performance.now()-t}
      }
      compare(a,b);pairs.push({cpuMs,gpuMs})
    }
    return {architecture:adapter.info.architecture,formula,power,count,maxIter,center,prepMs,coldMs,pairs,
      registers:job.program.registers,virtualRegisters:job.program.virtualRegisters,memoCount:job.program.memoCount,readbackBytes:cold.results[0]?.stateReadBytes,slices:cold.results[0]?.slices,rounds:cold.rounds,pages:cold.pages,pending:cold.pending.length,differences:0}
  }finally{device.destroy()}
}
// 実Worker/Runnerの確定GPU標本→バンド配色→生密度→完成RGBAをCPUと照合。
export async function runUniversalProductTests(){
  const reports=[]
  const tests=[
    makeCase('worker dynamic forms','sum(k,1,n+1,(c+zAt(Re(z)+1))*k)+0.2*z',100,{maxIter:4,count:12,mode:'antibuddha'}),
    makeCase('worker dynamic zeta','z+c+0.1*(zeta(z+2)-zeta(2))+0.1*zAt(Re(z)+1)',21,{maxIter:2,count:4,mode:'antibuddha'}),
    makeCase('worker Julia convergence','converge(z+c,z/2+0.1*zAt(Re(z)+1),z,1e-150)',21,{maxIter:4,count:4,julia:true,juliaC:[0,0],mode:'antibuddha'}),
    makeCase('worker preserve quadratic','z^2+c',21,{maxIter:4,count:8,mode:'antibuddha'}),
    makeCase('worker ordinary branch','iflt(n,128,z^3+c*(1+n/1024),z^3-c*(1+n/1024))',100,{maxIter:256,count:64,mode:'antibuddha'}),
    makeCase('worker escaping branch','iflt(n,1,c,6)',100,{maxIter:3,count:16,mode:'buddha'}),
  ]
  for(const item of tests){
    for(const band of ['perPoint','perTrajectory']){
      // 特殊関数と収束はサンプルが少なくても重いため、それぞれ一つのバンドで確認する。
      if(item!==tests[0]&&band==='perTrajectory')continue
      const params={...item.opts,samples:item.count,sampleSeed:seed,renderDelay:0,buddhaBandMode:band,
        palette:[{color:[255,80,20],weight:0.5},{color:[30,150,255],weight:0.5}],brightness:1,gamma:1.5}
      const rows=[]
      for(const kind of ['cpu','old-gpu','experimental']){
        let resolve,reject
        const complete=new Promise((r,j)=>{resolve=r;reject=j})
        let count=0
        const runner=new BuddhabrotRunner({workerCount:1,width:params.width,height:params.height,
          onProgress:e=>{count+=e.delta||0},onComplete:r=>r.error?reject(r.error):resolve(r)})
        try{
          const start=performance.now()
          await runner.start({...params,gpu:kind!=='cpu',experimentalUniversalGpu:kind==='experimental'})
          await complete
          const density=[runner.densityR.slice(),runner.densityG.slice(),runner.densityB.slice()]
          const rgba=new Uint8ClampedArray(params.width*params.height*4)
          mapBuddhabrotFrame(...density,rgba,params.brightness,params.gamma)
          rows.push({kind,ms:performance.now()-start,count,gpu:runner.deepGpuSamples,universal:runner.universalGpuSamples,density,rgba})
        }finally{runner.terminate()}
      }
      const [cpu,old,gpu]=rows
      assert(cpu.density.some(d=>d.some(v=>v>0)),item.name+' no visible density')
      assert(rows.every(r=>r.count===item.count&&r.density.every((d,i)=>d.every((v,j)=>v===cpu.density[i][j]))&&r.rgba.every((v,j)=>v===cpu.rgba[j])),item.name+' worker density/RGBA')
      assert(gpu.gpu===item.count&&gpu.universal<=item.count,item.name+' universal confirmation '+JSON.stringify(rows.map(r=>[r.kind,r.gpu,r.universal])))
      if(item===tests[0])assert(gpu.universal>0&&gpu.universal===item.count-old.gpu,'no unresolved forms were solved or an already confirmed sample was recomputed')
      reports.push({name:item.name,band,nonzero:cpu.density[0].filter(v=>v>0).length,comparisons:rows.map(({density,rgba,...r})=>r),differences:0})
    }
  }
  return {reports}
}
// 全プリセットの命令生成だけでなく通常式の実GPU逐次軌道も横断する。
// 特殊関数・Besselは今回の追加高速化対象外。既存の独立した特殊関数/フォーム検査を使う。
export async function runUniversalPresetOrbitTests({from=0,to=functionPresets.length,power=21,maxIter=2,count=1,started}={}){
  const adapter=await navigator.gpu.requestAdapter(),device=await adapter.requestDevice()
  const passed=[],failures=[],skipped=[]
  try{
    for(let i=from;i<to;i++){
      const p=functionPresets[i]
      if([7,22,26,27].includes(i)){skipped.push({index:i,label:p.label});continue;}
      started?.(p.label??p.expr)
      try{
        const item=makeCase('preset '+i,p.expr,power,{center:[p.coordX??-0.5,p.coordY??0],maxIter,count,mode:'antibuddha'})
        Object.assign(item.opts,{z0Real:p.z0Real??0,z0Imag:p.z0Imag??0,fractalType:p.fractalType??'custom'})
        const randoms=Array.from({length:count},(_,j)=>{const x=mix(seed^j);return [x/2**32,mix(seed^x^0x9e3779b9)/2**32]})
        const job=prepareUniversalJob(item.opts,randoms),cpu=job.samples.map(x=>oracle(job,x))
        const t=performance.now(),gpu=await executeUniversalJob(device,job,{split:'dynamic',workgroupSize:32,interleaved:true})
        assert(!gpu.pending.length,'unresolved '+JSON.stringify(gpu.unresolved))
        let visits=0
        for(const [j,e]of cpu.entries()){
          const g=gpu.results[j];assert(g.keep===e.keep&&g.visits.length===e.visits.length,'orbit length')
          for(let k=0;k<e.visits.length;k++){
            const a=g.visits[k],b=e.visits[k];visits++
            assert(a.z.every((v,m)=>v===b.z[m])&&a.pixel.every((v,m)=>v===b.pixel[m]),'raw point '+k+' '+a.z.map(String)+' != '+b.z.map(String))
          }
        }
        passed.push({index:i,label:p.label??p.expr,samples:count,visits,ms:performance.now()-t,registers:job.program.registers,virtualRegisters:job.program.virtualRegisters,differences:0})
      }catch(error){failures.push({index:i,label:p.label??p.expr,error:String(error.message??error)})}
    }
    return {architecture:adapter.info.architecture,power,maxIter,passed,skipped,failures}
  }finally{device.destroy()}
}
export async function runUniversalGpuTests(config={}) {
  const results=[]
  const selected=cases.filter(c=>!config.limit||config.limit.some(s=>c.name.includes(s)))
  if(!selected.length)throw Error('No matching prototype case')
  const adapter=await navigator.gpu?.requestAdapter()
  if(!adapter)throw Error('WebGPU adapter unavailable')
  const device=await adapter.requestDevice()
  try{
    for(const item of selected) {
      config.started?.(item.name)
      const randoms=Array.from({length:item.count},(_,i)=>{
        const x=mix(i^seed),y=mix(seed^x^0x9e3779b9);return [x/2**32,y/2**32]
      })
      const job=prepareUniversalJob(item.opts,randoms,{parallelZeta:config.parallelZeta,fuseZetaTail:config.fuseZetaTail,compactRegisters:config.compactRegisters,memoInvariant:config.memoInvariant})
      const start=performance.now(),expected=job.samples.map(s=>oracle(job,s)),cpuMs=performance.now()-start
      const deep=createDeepTrajectory({...item.opts,directOnly:true},getBuddhabrotProjection(item.opts.iterationFunction,item.opts.fractalType))
      const points=new Int32Array((item.opts.maxIter+1)*2)
      for(const [i,[rx,ry]]of randoms.entries()){
        const r=item.opts.samplingRadius?item.opts.samplingRadius*Math.sqrt(rx):0,a=2*Math.PI*ry
        const len=deep(points,rx,ry,r*Math.cos(a),-r*Math.sin(a)),e=expected[i]
        assert(len===(e.keep?e.visits.length:0),item.name+' CPU contract length '+i)
        if(e.keep)for(let j=0;j<len;j++)assert(points[2*j]===e.visits[j].pixel[0]&&points[2*j+1]===e.visits[j].pixel[1],item.name+' CPU contract pixel')
      }
      const t=performance.now()
      const split=config.split??'dynamic'
      const gpu=await executeUniversalJob(device,job,{...(item.limbs?{initialLimbs:item.limbs}:{}),split,stepsPerDispatch:config.stepsPerDispatch,chunkSweeps:config.chunkSweeps,divisionDigits:config.divisionDigits,batchSize:config.batchSize,zetaWorkers:config.zetaWorkers,tailChunk:config.tailChunk,fuseControl:config.fuseControl,workgroupSize:config.workgroupSize,interleaved:config.interleaved,compactStorage:config.compactStorage,smallRegisters:config.smallRegisters})
      const gpuMs=performance.now()-t
      assert(gpu.pending.length===0,item.name+' GPU capacity exhausted: '+JSON.stringify(gpu.rounds))
      // ゼータの項は、CPU では素数の項の積、GPU では項ごとの指数関数で求めるため、最下位の桁の丸めだけが違う。
      const slack=item.opts.iterationFunction.includes('zeta')?4096n:0n
      let visited=0,visible=0,kept=0
      for(const [i,e]of expected.entries()){
        const g=gpu.results[i]
        assert(g.keep===e.keep&&g.visits.length===e.visits.length,item.name+' orbit length '+i+' GPU '+g.visits.length+' CPU '+e.visits.length)
        for(let j=0;j<g.visits.length;j++){
          visited++;const a=g.visits[j],b=e.visits[j]
          assert(a.z.every((v,k)=>v-b.z[k]<=slack&&b.z[k]-v<=slack),item.name+' raw fixed-point difference sample '+i+' step '+j+' '+a.z.map(String)+' vs '+b.z.map(String))
          assert(a.pixel[0]===b.pixel[0]&&a.pixel[1]===b.pixel[1],item.name+' pixel difference sample '+i+' step '+j)
          if(e.keep&&a.pixel[0]>=0&&a.pixel[1]>=0)visible++
        }
        if(e.keep)kept++
      }
      const a=density(expected,item.opts.width,item.opts.height),b=density(gpu.results,item.opts.width,item.opts.height)
      assert(a.every((v,i)=>v===b[i]),item.name+' density difference')
      if(item.limbs||config.smallRegisters&&item.name==='small register capacity retry')assert(gpu.rounds.length>1,item.name+' failed to exercise capacity retry')
      if(config.smallRegisters&&item.name.startsWith('small register'))assert(gpu.pages.some(page=>page.memoryBytes===page.samples*56),item.name+' missed native small integer tier')
      if(item.name==='vm ring history')assert(job.historyRing&&job.historySlots===3,'literal history ring')
      results.push({name:item.name,formula:item.opts.iterationFunction,precision:job.precision,samples:item.count,kept,visited,visible,
        strategy:split==='dynamic'?'dynamic':split?'split':'monolithic',sweeps:gpu.results[0]?.sweeps,slices:gpu.results[0]?.slices,stateReadBytes:gpu.results[0]?.stateReadBytes,divisionDispatches:gpu.results.reduce((n,r)=>n+(r?.divisionDispatches??0),0),registers:job.program.registers,virtualRegisters:job.program.virtualRegisters,memoCount:job.program.memoCount,historySlots:job.historySlots,historyRing:job.historyRing,pages:gpu.pages,gpuMs,cpuMs,rounds:gpu.rounds,attempts:gpu.attempts,settings:item.opts,differences:0})
      if(config.progress)config.progress(results.at(-1))
    }
  }finally{device.destroy()}
  return {architecture:adapter.info.architecture,results}
}
// 画素境界の整数比較・異なる精度でのパイプライン再利用・実用経路の制約を独立オラクルで検証。
export async function runUniversalPracticalTests(){
  const adapter=await navigator.gpu?.requestAdapter(),device=await adapter?.requestDevice()
  if(!device)throw Error('WebGPU unavailable')
  const reports=[]
  try{
    const {opts}=makeCase('projection boundaries','z+c',100,{center:[0.125,-0.25],julia:true,juliaC:[0,0],maxIter:1,mode:'antibuddha'})
    const job=prepareUniversalJob(opts,[])
    const base=job.projectionTable,table=job.constants
    assert(base>0,'projection table')
    const xs=[table[13],table[base],table[base+Math.floor(opts.width/2)-1],table[14]+1n]
    const ys=[table[15]-1n,table[base+opts.width-1],table[base+opts.width-1+Math.floor(opts.height/2)-1],table[16]]
    for(const [i,x]of xs.entries())for(const d of [-1n,0n,1n])job.samples.push([0n,0n,x+d,ys[i]+d])
    const expected=job.samples.map(s=>oracle(job,s))
    for(const candidate of [job,{...job,projectionTable:0,minimumLimbs:undefined}]){
      const got=await executeUniversalJob(device,candidate,{split:'dynamic',batchSize:job.samples.length})
      assert(!got.pending.length,'projection unresolved')
      assert(got.results.every((g,i)=>g.keep===expected[i].keep&&g.visits.length===expected[i].visits.length&&g.visits.every((v,j)=>v.pixel.every((p,k)=>p===expected[i].visits[j].pixel[k])&&v.z.every((p,k)=>p===expected[i].visits[j].z[k]))),'integer boundary parity')
      reports.push({case:candidate.projectionTable?'table boundaries':'large table fallback',samples:got.results.length,differences:0})
    }
    // 異なる固定点精度・容量でも、共通命令群は同じパイプラインを使用できる。
    for(const power of [100,350,500]){
      const item=makeCase('shared precision','z^3+c*(1+n/1024)',power,{maxIter:4,count:3,mode:'antibuddha'})
      const job=prepareUniversalJob(item.opts,[[.25,.25],[.5,.5],[.875,.625]])
      const stages=[],t=performance.now(),got=await executeUniversalJob(device,job,{split:'dynamic',stepsPerDispatch:128,interleaved:true,onPipeline:r=>stages.push(r)})
      assert(!got.pending.length,'runtime precision pending')
      const expected=job.samples.map(s=>oracle(job,s))
      assert(got.results.every((g,i)=>g.keep===expected[i].keep&&g.visits.length===expected[i].visits.length&&g.visits.every((v,j)=>v.pixel.every((p,k)=>p===expected[i].visits[j].pixel[k])&&v.z.every((p,k)=>p===expected[i].visits[j].z[k]))),'runtime precision parity')
      if(power!==100)assert(stages.every(s=>s.reused),'precision pipeline did not reuse')
      reports.push({case:'shared precision',power,ms:performance.now()-t,stages,differences:0})
    }
    for(const [formula,maxIter,reason]of [['z+sum(k,1,4,k*c)',16,null],['sum(k,1,n+2,exp(z+c*k))',16,null],['0.01*sum(k,1,64,exp(z+c*k))+c',16,'expensive-literal-loop'],['z/(2+z)+c',16,null],['z+zDelay(2)+c',10000,null],['z+zAt(Re(z)+1)+c',10000,'history-memory'],['zeta(z+2)+c',16,'special-function']]){
      const item=makeCase('admission',formula,100,{maxIter})
      const admission=practicalUniversalAdmission(device,prepareUniversalJob(item.opts,[],{rawVisits:false}))
      assert(reason?admission.reason===reason:admission.eligible,'practical eligibility '+formula+JSON.stringify(admission))
      reports.push({case:'practical eligibility',formula,...admission})
    }
    const ringCase=makeCase('pooled register history','0.5*z+c+0.25*zDelay(2)',100,{maxIter:16,count:4,mode:'antibuddha'})
    let reused=0
    for(const offset of [.125,.375]){
      const job=prepareUniversalJob(ringCase.opts,Array.from({length:4},(_,i)=>[offset+i/16,.875-i/16]))
      const got=await executeUniversalJob(device,job,{split:'dynamic',batchSize:4,reuseBuffers:true})
      const expected=job.samples.map(s=>oracle(job,s))
      assert(!got.pending.length&&got.results.every((g,i)=>g.keep===expected[i].keep&&g.visits.length===expected[i].visits.length&&g.visits.every((v,j)=>v.pixel.every((p,k)=>p===expected[i].visits[j].pixel[k])&&v.z.every((p,k)=>p===expected[i].visits[j].z[k]))),'reused arena parity')
      reused+=got.results[0].reusedBytes??0
    }
    assert(reused>0,'reused arena was not exercised')
    reports.push({case:'initialized reused arena',reusedBytes:reused,differences:0})
    const channel=new MessageChannel()
    const client=makeUniversalGpuClient(channel.port1,opts,{timeoutMs:30})
    let cancelled=false
    try{await client.warm()}catch{cancelled=true}finally{channel.port2.close()}
    assert(cancelled,'service timeout must reject')
    reports.push({case:'service timeout',cancelled:true})
    const relay=new MessageChannel(),late=makeUniversalGpuClient(relay.port1,opts,{timeoutMs:500})
    relay.port2.onmessage=({data})=>{
      if(data.cmd==='compute')relay.port2.postMessage({id:data.id,results:[data.coordinates[0][0]]})
    }
    try{
      const old=late.compute([[0.25,0]])
      late.cancel()
      assert((await old).results.length===0,'cancelled remote result')
      const current=await late.compute([[0.75,0]])
      assert(current.results.length===1&&current.results[0]===0.75,'late result from cancelled pilot')
      reports.push({case:'service stale reply',cancelled:true})
    }finally{late.dispose();relay.port2.close()}

  }finally{device.destroy()}
  return {architecture:adapter.info.architecture,reports}
}
// 実アプリ入口から超深倍率を設定し、描画要求の実際の固定点倍率まで比較する。
export async function runUniversalZoomInputTests() {
  for (const value of [Infinity, NaN, null, 0, '0', '', 'Infinity', '-1e350']) {
    let rejected = false
    try { benchmarkZoomText(value) } catch { rejected = true }
    assert(rejected, 'Invalid zoom accepted: ' + value)
  }
  let wrongZoomRejected = false
  try { assertBenchmarkFixedZoom(fixed(32000n << 76n, 76), '1e350') } catch { wrongZoomRejected = true }
  assert(wrongZoomRejected, 'Incorrect fallback zoom accepted')
  let wrongCenterRejected=false
  try{assertBenchmarkFixedCenter([fixed(0n,76),fixed(0n,76)],'0.125','-0.25')}catch{wrongCenterRejected=true}
  assert(wrongCenterRejected,'Incorrect fallback center accepted')
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:1174px;height:936px;border:0;display:block'
  const loaded = new Promise(resolve => frame.addEventListener('load', resolve, { once: true }))
  frame.src = '../index.html'
  document.body.append(frame)
  const delay = ms => new Promise(resolve => setTimeout(resolve, ms))
  async function waitFor(check, message) {
    const end = performance.now() + 30000
    while (!check()) { if (performance.now() > end) throw Error(message); await delay(25) }
  }
  try {
    await loaded
    const doc = frame.contentDocument, win = doc.defaultView, get = id => doc.getElementById(id)
    await waitFor(() => get('mandelbrot-canvas').width > 1 && get('renderTimeValue').textContent.includes('ms'), 'Initial render missing')
    const set = (id, value) => { const el = get(id); el[typeof value === 'boolean' ? 'checked' : 'value'] = value; el.dispatchEvent(new win.Event('change', { bubbles:true })) }
    set('max-iterations', '2'); set('canvas-scale', '25'); set('gpu', false); set('buddha-gpu', false)
    set('buddha-iterations', '64'); set('buddhaMode', 'antibuddha')
    const render = get('buddha-render'), idle = render.textContent.trim(), records = []
    const proto = win.Worker.prototype, original = proto.postMessage
    let observed = []
    proto.postMessage = function(data, ...args) {
      if (data?.cmd === 'start' && data.fixedView && data.samples > 0) observed.push(data.fixedView)
      return original.call(this,data,...args)
    }
    try {
      for (const requested of ['1e350','1e500']) {
        if (get('buddha-toggle').checked) get('canvas-view-normal').click()
        const x='0.125',y='-0.25'
        get('coordX').value = x; get('coordY').value = y; get('coordZoom').value = benchmarkZoomText(requested)
        get('applyCoords').click()
        await waitFor(() => render.textContent.trim() === idle && !render.disabled,'Coordinate setting did not settle')
        await delay(300)
        observed = []; render.click()
        await waitFor(() => observed.length > 0 && get('buddha-toggle').checked && render.textContent.trim() === idle,'Buddhabrot render did not finish')
        for (const view of observed) { assertBenchmarkFixedZoom(view.zoom,requested); assertBenchmarkFixedCenter(view.center,x,y) }
        records.push({requested,workerCount:observed.length,actual:observed[0].zoom,center:observed[0].center})
      }
    } finally { proto.postMessage = original }
    return { records, rejectedInvalid:true, rejectedWrongFallback:true,rejectedWrongCenter:true }
  } finally { frame.remove() }
}

if(document.getElementById('result')){
  const el=document.getElementById('result'),limit=new URLSearchParams(location.search).get('case')
  try{
    // 実用対象の代表式を通常検査。特殊関数、全フォーム、長履歴の詳細オラクルは case=all に残す。
    const smoke=['moving polynomial','moving division 500','branch and local','vm ring history','vm invariant lazy branch',
      'vm ordinary polynomial 500','vm branch 350','signed dyadic and n table','capacity retry','generic integer powers','shared iteration predicate']
    const report=limit==='compact storage'?await runUniversalGpuTests({limit:['small register','signed dyadic and n table','dyadic left shift','vm branch 350','vm ordinary polynomial 500'],compactStorage:true,smallRegisters:true,interleaved:true,workgroupSize:32,chunkSweeps:4,batchSize:64}):limit==='zoom input'?await runUniversalZoomInputTests():limit==='dyadic arithmetic'?await runDyadicOracleTests():limit==='division arithmetic'?await runDivisionOracleTests():limit==='multiplication arithmetic'?await runDivisionOracleTests({operation:'multiply'}):limit==='correction'?await runUniversalCorrectionProbe({rounds:3,count:1024,runAuto:true,crossover:true}):limit==='practical'?await runUniversalPracticalTests():limit==='scheduling'?await runUniversalSchedulingTests():limit==='product worker'?await runUniversalProductTests():limit==='presets ordinary'?await runUniversalPresetOrbitTests({started:name=>{el.textContent='Running '+name+'…'}}):await runUniversalGpuTests({limit:limit==='all'?undefined:limit?[limit]:smoke,started:name=>{el.textContent='Running '+name+'…'}})
    if(limit==='presets ordinary'&&report.failures.length)throw Error(JSON.stringify(report.failures))
    el.textContent='PASS: universal GPU prototype\n'+JSON.stringify(report,null,2)
  }catch(error){
    el.textContent='FAIL: '+(error.stack||error)
    throw error
  }
}
// 同じ旧GPUの未確定標本番号・乱数列でCPU/汎用GPU/適応補正を比較する。
export async function runUniversalCorrectionProbe({limit,rounds=3,runAuto=true,count=2048,crossover=false,poolCompare=false,primaryAuto=false,localOverride,executionOverrides={}}={}){
  const tests=[
    makeCase('branch100','iflt(n,128,z^3+c*(1+n/1024),z^3-c*(1+n/1024))',100,{maxIter:256,mode:'antibuddha'}),
    makeCase('branch350','iflt(n,64,z^3+c*(1+n/1024),z^3-c*(1+n/1024))',350,{maxIter:128,mode:'antibuddha'}),
    makeCase('poly100','z^3+c*(1+n/1024)',100,{maxIter:256,mode:'antibuddha'}),
    makeCase('poly350','z^3+c*(1+n/1024)',350,{maxIter:128,mode:'antibuddha'}),
    makeCase('sparse-moving-division','2*z+sin(z/(2+z))+c',100,{center:[0.3,-0.12],maxIter:256}),
    makeCase('ordinary-division','iflt(n,8,z/(2+z)+c,z/2+c)',100,{center:[0.13,-0.08],maxIter:24,mode:'antibuddha'}),
    makeCase('small-loop','0.2*sum(k,1,4,z+c*k)+c',100,{center:[0.1,-0.07],maxIter:16,mode:'antibuddha'}),
    makeCase('heavy-exp-control','0.01*sum(k,1,64,exp(z+c*k))+c',100,{center:[0.001,-0.002],maxIter:2,mode:'antibuddha'}),
  ];
  const adapter=await navigator.gpu?.requestAdapter(),device=await adapter?.requestDevice()
  if(!device)throw Error('WebGPU unavailable')
  const reports=[]
  const key=mix(seed)
  const same=(a,b)=>a.length===b.length&&a.every((x,i)=>x===b[i])
  const digest=async x=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',x)),n=>n.toString(16).padStart(2,'0')).join('')
  try{
    for(const test of tests.filter(t=>!limit||limit.includes(t.name))){
      const opts={...test.opts,width:377,height:440},total=test.name==='heavy-exp-control'?16:count
      assertBenchmarkFixedZoom(opts.fixedView.zoom, `1e${test.power}`)
      const randoms=Array.from({length:total},(_,i)=>{const x=mix(i^key);return [x/2**32,mix(key^x^0x9e3779b9)/2**32]})
      const projection=getBuddhabrotProjection(opts.iterationFunction,opts.fractalType),trace=createDeepTrajectory(opts,projection)
      const direct=createDeepTrajectory({...opts,directOnly:true},projection),points=new Int32Array(2*(opts.maxIter+1))
      const cpuOne=([x,y])=>{const n=direct(points,x,y,0,0);return points.slice(0,n*2)}
      let start=performance.now(),primary=await trace.prepareGpu(device,()=>false),primaryPrepMs=performance.now()-start
      const unknown=[],known=new Map(); start=performance.now()
      try{
        if(primary)for(let at=0;at<total;at+=primary.capacity){
          const size=Math.min(primary.capacity,total-at),read=await primary.compute(size,i=>randoms[at+i])
          for(let i=0;i<size;i++){const n=read(points,i);if(n===null)unknown.push(at+i);else known.set(at+i,points.slice(0,n*2))}
        }else for(let i=0;i<total;i++)unknown.push(i)
      }finally{primary?.dispose()}
      const primaryRunMs=performance.now()-start,unresolved=unknown.map(i=>randoms[i])
      const idHash=await digest(Uint32Array.from(unknown))
      start=performance.now()
      const job=prepareUniversalJob({...opts,samples:total},unresolved,{rawVisits:false}),prepMs=performance.now()-start
      const admission=practicalUniversalAdmission(device,job)
      const expected=unresolved.map(cpuOne)
      let knownErrors=0
      for(const [i,row]of known){
        const expected=cpuOne(randoms[i])
        if(row.length!==expected.length){knownErrors++;continue}
        for(let k=0;k<row.length;k+=2){const a=row[k]>=0&&row[k+1]>=0&&row[k]<opts.width&&row[k+1]<opts.height,b=expected[k]>=0&&expected[k+1]>=0&&expected[k]<opts.width&&expected[k+1]<opts.height
          if(a!==b||(a&&(row[k]!==expected[k]||row[k+1]!==expected[k+1]))){knownErrors++;break}
        }
      }
      assert(knownErrors===0,test.name+' primary oracle mismatch')
      const heavy=job.historySlots>0||job.program.used.some(n=>['ZSUM','ZTAIL','EXP','LOG','LOG10','SQRT','ATANSQRT','SIN','COS','TAN','SINH','COSH','TANH','POWER','MULDIV','DIVINT','ABS','ARG'].includes(n))
      const config={split:'dynamic',batchSize:heavy?32:512,chunkSweeps:4,targetSliceMs:heavy?12:16,interleaved:!heavy,workgroupSize:heavy?8:32,maxPageBytes:48*1024**2,...executionOverrides}
      const cpu=()=>unresolved.map(cpuOne)
      async function gpu(reuseBuffers){
        const result=await executeUniversalJob(device,job,{...config,...(reuseBuffers===undefined?{}:{reuseBuffers})})
        const corrected=expected.map((_,i)=>{const r=result.results[i];return r?r.keep?r.points:new Int32Array(0):cpuOne(unresolved[i])})
        const mismatch=corrected.findIndex((a,i)=>!same(a,expected[i]))
        assert(mismatch===-1,test.name+' GPU correction mismatch at sample '+unknown[mismatch])
        return {resolved:result.results.filter(Boolean).length,unresolved:result.pending.length,pages:result.pages,slices:result.results.find(Boolean)?.slices,readback:result.results.find(Boolean)?.stateReadBytes,reusedBytes:result.results.find(Boolean)?.reusedBytes}
      }
      const report={name:test.name,opts,total,unknown:unknown.length,unknownIds:unknown,idHash,known:known.size,primaryPrepMs,primaryRunMs,prepMs,admission,knownErrors,pairs:[]}
      if(!unresolved.length){reports.push(report);continue}
      if(admission.eligible){
        start=performance.now();const cold=await gpu();report.cold={ms:performance.now()-start,...cold}
        for(let r=0;r<rounds;r++){
          const pair={}
          for(const backend of r%2?['gpu','cpu']:['cpu','gpu']){
            const t=performance.now();if(backend==='cpu'){const out=cpu();assert(out.every((v,i)=>same(v,expected[i])),'CPU repeat');pair.cpuMs=performance.now()-t}
            else {pair.result=await gpu();pair.gpuMs=performance.now()-t}
          }
          report.pairs.push(pair)
        }
        if(poolCompare){
          report.poolPairs=[]
          for(let r=0;r<5;r++){
            const pair={}
            for(const reuse of r%2?[true,false]:[false,true]){
              const t=performance.now(),result=await gpu(reuse)
              pair[reuse?'reuse':'fresh']={ms:performance.now()-t,reusedBytes:result.reusedBytes}
            }
            report.poolPairs.push(pair)
          }
        }
        if(crossover&&unknown.length>=16){
          report.crossover=[]
          for(const size of [16,64,128,256,512].filter(n=>n<=unknown.length)){
            const subset={...job,samples:job.samples.slice(0,size)},pairs=[]
            for(let r=0;r<3;r++){
              const row={}
              for(const backend of r%2?['gpu','cpu']:['cpu','gpu']){
                const t=performance.now()
                if(backend==='cpu'){for(let i=0;i<size;i++)assert(same(cpuOne(unresolved[i]),expected[i]),'prefix CPU');row.cpuMs=performance.now()-t}
                else{const got=await executeUniversalJob(device,subset,config);assert(!got.pending.length,'prefix GPU capacity');assert(got.results.every((g,i)=>same(g.keep?g.points:new Int32Array(0),expected[i])),'prefix GPU');row.gpuMs=performance.now()-t}
              }
              pairs.push(row)
            }
            report.crossover.push({size,pairs})
          }
        }
        if(runAuto&&unknown.length>=16){
          const worker=new Worker(new URL('../buddhabrotWorker.mjs',import.meta.url),{type:'module'}),{port1,port2}=new MessageChannel()
          worker.postMessage({cmd:'universalConnect',jobId:'correction-'+test.name,port:port1},[port1])
          const client=makeUniversalGpuClient(port2,{...opts,samples:total})
          const ref=prepareExperimentalUniversalGpu(device,{...opts,samples:total},null,()=>false,async()=>client,{automatic:true,cpuMsPerSample:report.pairs.map(x=>x.cpuMs).sort((a,b)=>a-b)[Math.floor(rounds/2)]/unknown.length,cpuFallbackRatio:unknown.length/total,remainingCpuMs:report.pairs.map(x=>x.cpuMs).sort((a,b)=>a-b)[Math.floor(rounds/2)],localAutomatic:localOverride})
          try{
            start=performance.now();const ready=await ref.warm();report.autoPrepMs=performance.now()-start
            if(ready){
              start=performance.now();let actual=0,finished=0,since=start
              for(let at=0;at<unresolved.length;){
                const n=Math.min(ref.capacity,unresolved.length-at),read=await ref.compute(n,i=>unresolved[at+i],{start:at,nextCount:Math.min(ref.capacity,unresolved.length-at-n)})
                for(let i=0;i<n;i++){
                  let len=read(points,i),row
                  if(len===null)row=cpuOne(unresolved[at+i]);else{actual++;row=points.slice(0,len*2)}
                  assert(same(row,expected[at+i]),test.name+' auto correction mismatch '+(at+i))
                  if(++finished%100===0&&performance.now()-since>=8){await new Promise(resolve=>setTimeout(resolve,0));since=performance.now()}
                }
                at+=n
              }
              report.auto={ms:performance.now()-start,resolved:actual,cpu:unknown.length-actual,local:ref.localPractical}
            }
          }finally{ref?.dispose();client.dispose();worker.terminate()}
        }
        if(primaryAuto&&known.size&&unknown.length>=16){
          const service=new Worker(new URL('../buddhabrotWorker.mjs',import.meta.url),{type:'module'}),{port1,port2}=new MessageChannel()
          service.postMessage({cmd:'universalConnect',jobId:'primary-mask-'+test.name,port:port1},[port1])
          const client=makeUniversalGpuClient(port2,{...opts,samples:total}),unknownMap=new Map(unknown.map((id,i)=>[id,expected[i]]))
          let cursor=0
          const primaryMask={capacity:Math.min(total,4096),dispose(){},async compute(n){
            const at=cursor;cursor+=n
            return (out,i)=>{const row=known.get(at+i);if(!row)return null;out.set(row);return row.length/2}
          }}
          const adaptive=prepareExperimentalUniversalGpu(device,{...opts,samples:total},primaryMask,()=>false,async()=>client,{automatic:true,cpuMsPerSample:report.pairs.map(x=>x.cpuMs).sort((a,b)=>a-b)[Math.floor(rounds/2)]/unknown.length,cpuFallbackRatio:unknown.length/total,remainingCpuMs:report.pairs.map(x=>x.cpuMs).sort((a,b)=>a-b)[Math.floor(rounds/2)],localAutomatic:localOverride})
          try{
            const ready=await adaptive.warm()
            if(ready){
              const begin=performance.now();let actual=0,cpu=0,since=begin
              for(let at=0;at<total;){
                const n=Math.min(adaptive.capacity,total-at),read=await adaptive.compute(n,i=>randoms[at+i],{start:at,nextCount:Math.min(adaptive.capacity,total-at-n)})
                for(let i=0;i<n;i++){
                  const id=at+i,knownRow=known.get(id),expected=knownRow??unknownMap.get(id)
                  let len=read(points,i),row
                  if(len===null){cpu++;row=cpuOne(randoms[id])}else{if(read.isUniversal?.(i))actual++;row=points.slice(0,len*2)}
                  assert(same(row,expected),test.name+' primary-mask correction mismatch '+id)
                  if((id+1)%100===0&&performance.now()-since>=8){await new Promise(resolve=>setTimeout(resolve,0));since=performance.now()}
                }
                at+=n
              }
              report.autoPrimaryMask={ms:performance.now()-begin,resolved:actual,cpu,oldGpu:known.size,local:adaptive.localPractical}
            }
          }finally{adaptive.dispose();client.dispose();service.terminate()}
        }
      }else{
        // 対象外は強制GPUに投入せず、同じリストのCPUだけを計測。
        for(let r=0;r<rounds;r++){const t=performance.now();cpu();report.pairs.push({cpuMs:performance.now()-t})}
      }
      reports.push(report)
    }
    return {architecture:adapter.info.architecture,seed,reports}
  }finally{device.destroy()}
}
