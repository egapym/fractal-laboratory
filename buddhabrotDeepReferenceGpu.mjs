import { getParsedIteration } from './customFunctionParser.mjs'
import { parseExprFromString } from './wgslCompiler.mjs'
import { toNumber } from './fxp.mjs'
import { buddhabrotSparseCapacity, prepareBuddhabrotSparseGpu, BUDDHA_GPU_PATTERN_START } from './buddhabrotSparseGpu.mjs'

const zero = [0, 0]
const rho = 0.001
const pad = 1.0000000000001
const guard = 64 * Number.EPSILON
const norm = z => Math.hypot(...z)
const add = (a,b,s=1) => [a[0]+s*b[0],a[1]+s*b[1]]
const mul = (a,b) => [a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0]]
const ball = (z,r=0) => ({z,r})
const size = a => norm(a.z)+a.r
const rounded = z => ball(z,(guard*norm(z)+1e-300)*pad)
const plus = (a,b,s=1) => ball(add(a.z,b.z,s),(a.r+b.r+guard*(size(a)+size(b))+1e-300)*pad)
const times = (a,b) => ball(mul(a.z,b.z),(size(a)*b.r+norm(b.z)*a.r+guard*size(a)*size(b)+1e-300)*pad)
const empty = ball(zero), one = ball([1,0])
const inv = a => {
  const m = norm(a.z), low = (m*(1-guard)-a.r)/pad
  if (!(low > 1/128)) return null
  const q = a.z[0]**2+a.z[1]**2
  const z = [a.z[0]/q,-a.z[1]/q]
  return ball(z,(a.r/(low*m)+guard*norm(z)+1e-300)*pad)
}
// |k|≤4 の範囲では40項と e^4 * 4^41/41! < 1e-20 で値・導関数を囲う。
function series(k,circular) {
  if (!(size(k)<=4)) return null
  let even=one, odd=empty, term=one
  for (let n=1;n<=40;n++) {
    term=times(times(term,k),rounded([1/n,0]))
    const sign=circular&&(n&2)?-1:1
    if(n&1) odd=plus(odd,term,sign)
    else even=plus(even,term,sign)
  }
  return [ball(even.z,even.r+1e-20),ball(odd.z,odd.r+1e-20)]
}

// 固定 c・定数・反復番号だけの部分式は、CPU と同じ固定小数点演算で正確に評価する。
// 特殊関数を含んでも、標本によって変わらない部分なら微分・近似を行わない。
function fixedInvariant(n,math,c,allowIndex,allowC) {
  if (!n) return null
  if (n.type==='number') {
    if(n.value.length>128) return null
    const x=math.literal(n.value)
    return () => x
  }
  if(n.type==='ident') {
    if(n.name==='Math.PI') return () => math.pi()
    if(n.name==='Math.E') return () => math.exp(math.unit)
    if(n.name==='iterIndex'&&allowIndex) return i=>math.integer(i)
    if(allowC) {
      if(n.name==='c')return ()=>c
      if(n.name==='cReal'||n.name==='cImag')return ()=>c[Number(n.name==='cImag')]
    }
    return null
  }
  if(n.type==='tuple') {
    const [a,b]=n.items.map(x=>fixedInvariant(x,math,c,allowIndex,allowC))
    return a&&b&& (i=>[a(i),b(i)])
  }
  if(n.type==='unary'&&(n.op==='-'||n.op==='+')) {
    const a=fixedInvariant(n.arg,math,c,allowIndex,allowC)
    return a&&(i=>n.op==='-'?-a(i):a(i))
  }
  if(n.type==='binary') {
    const a=fixedInvariant(n.left,math,c,allowIndex,allowC), b=fixedInvariant(n.right,math,c,allowIndex,allowC)
    if(!a||!b)return null
    if(n.op==='+')return i=>a(i)+b(i)
    if(n.op==='-')return i=>a(i)-b(i)
    if(n.op==='*')return i=>math.mul(a(i),b(i))
    return null
  }
  if(n.type!=='call'||!math.functions[n.name])return null
  const args=n.args.map(x=>fixedInvariant(x,math,c,allowIndex,allowC))
  if(!args.every(Boolean))return null
  if(n.name==='complexPower') {
    if(n.args[1].type==='number'&&n.args[1].value==='2')return i=>{
      const [x,y]=args[0](i), xy=math.mul(x,y)
      return math.check([math.mul(x,x)-math.mul(y,y),xy+xy])
    }
    return i=>{
      const p=args[1](i)
      return math.power(args[0](i),typeof p==='bigint'?[p,0n]:p,typeof p==='bigint')
    }
  }
  return i=>{
    const v=math.functions[n.name](...args.map(f=>f(i)))
    return Array.isArray(v)?math.check(v):v
  }
}

const SLOTS=16, PATTERN=BUDDHA_GPU_PATTERN_START
const HISTORY=2, VARIABLES=2+HISTORY
const noGradient=Array(VARIABLES).fill(empty)

// t=max(|δz|,|δc|,|δhistory|)≤rho の領域で F(K+d)=F(K)+ΣAi*di+E、|E|≤rt²。
// CPU 固定小数点の中間丸めも q 量子で別に囲う。参照は画面中心に留まる必要がない。
export function compileBuddhabrotReferenceModel(formula,math,c,mask) {
  const {seed,step}=getParsedIteration(formula)
  if(seed!==undefined||step.length>4096)return null
  const root=parseExprFromString(step)
  const fixedC=(mask&3)===3
  let nodes=0, history=0, historyWindow=1, fullHistory=false
  const fromFixed=z=>rounded(z.map(x=>toNumber(x,Number(math.bits))))
  function make(k,gradient,r,q) {
    const s=gradient.reduce((t,a)=>t+size(a),0), bound=(size(k)+s*rho+r*rho*rho)*pad
    if(!(bound<2**32&&s<2**20&&r>=0&&r<2**32&&q>=0&&q<2**80))return null
    return {k,gradient,r,q,s,bound}
  }
  const constant=z=>make(fromFixed(z),noGradient,0,0)
  const variable=(z,slot)=>make(fromFixed(z),noGradient.map((v,i)=>i===slot?one:v),0,0)
  function combine(a,b,product,sign=1) {
    if(!a||!b)return null
    if(!product)return make(plus(a.k,b.k,sign),a.gradient.map((v,i)=>plus(v,b.gradient[i],sign)),
      (a.r+b.r)*pad,(a.q+b.q)*pad)
    const r=a.s*b.s+(size(a.k)+a.s*rho)*b.r+(size(b.k)+b.s*rho)*a.r+a.r*b.r*rho*rho
    return make(times(a.k,b.k),a.gradient.map((v,i)=>plus(times(v,b.k),times(a.k,b.gradient[i]))),
      r*pad,(2*(a.bound*b.q+b.bound*a.q)+8)*pad)
  }
  function reciprocal(a) {
    if(!a)return null
    const k=inv(a.k), low=(norm(a.k.z)*(1-guard)-a.k.r)/pad
    const margin=(low-a.s*rho-a.r*rho*rho)*0.999999999999
    if(!k||!(margin>1/128))return null // 固定小数点の除算ガード(1e-12)に十分な距離
    const derivative=times(times(k,k),ball([-1,0]))
    const r=size(derivative)*a.r+(a.s+a.r*rho)**2/(low*low*margin)
    return make(k,a.gradient.map(v=>times(derivative,v)),r*pad,(a.q/(margin*margin)+8)*pad)
  }
  function transcendental(a,name) {
    if(!a||!(a.bound<=4))return null
    const circular=name==='complexSin'||name==='complexCos'
    const pair=series(a.k,circular)
    if(!pair)return null
    const [even,odd]=pair, exp=name==='complexExp', cosine=name==='complexCos'||name==='complexCosh'
    const k=exp?plus(even,odd):cosine?even:odd
    const derivative=exp?k:cosine?circular?times(odd,ball([-1,0])):odd:even
    const lipschitz=2**Math.ceil(2*(a.bound+rho))
    const second=!exp&&!cosine?Math.min(1,a.bound+rho)*lipschitz:lipschitz
    return make(k,a.gradient.map(v=>times(derivative,v)),
      (size(derivative)*a.r+0.5*second*(a.s+a.r*rho)**2)*pad,
      (lipschitz*a.q+(a.bound<0.5?2**20:2**44))*pad)
  }
  function compile(n) {
    if(!n||++nodes>64)return null
    if(n.type==='ident'&&n.name==='z')return f=>variable(f.z,0)
    if(!fixedC&&n.type==='tuple'&&n.items[0]?.name==='cReal'&&n.items[1]?.name==='cImag')
      return ()=>variable(c,1)
    // 不変項は参照の各ステップでなく最初の一回だけ評価する。
    const fixed=fixedInvariant(n,math,c,false,fixedC)
    if(fixed) {
      const v=fixed(0), model=constant(Array.isArray(v)?v:[v,0n])
      return ()=>model
    }
    if(n.type!=='call')return null
    if(n.name==='complexZAt'||n.name==='complexZDelay') {
      if(++history>HISTORY)return null
      const slot=history-1, index=fixedInvariant(n.args[0],math,c,true,false)
      if(!index)return null // z/cに依存する添字と履歴入り添字は別経路
      // 定数の遅延のみなら直近の必要な点だけを保存する。過去の絶対添字・動的遅延は全軌道を保持。
      const fixed=n.name==='complexZDelay'&&fixedInvariant(n.args[0],math,c,false,false)
      const v=fixed&&fixed(0), lag=Array.isArray(v)?Math.max(0,Number(v[0]/math.unit)):Infinity
      if(Number.isSafeInteger(lag)&&lag<8192)historyWindow=Math.max(historyWindow,lag+1)
      else fullHistory=true
      return f=>{
        const value=index(f.n)
        if(!Array.isArray(value))return null
        const k=Math.max(0,Number(value[0]/math.unit))
        if(!Number.isSafeInteger(k))return null
        const at=n.name==='complexZAt'?k:f.n-k
        if(at<0||at>f.n) {
          f.indices[slot]=-1
          return constant(math.zero)
        }
        f.indices[slot]=at
        return variable(f.history[at],slot+2)
      }
    }
    const a=compile(n.args[0])
    if(!a)return null
    if(n.name==='complexPower'&&n.args.length===2) {
      const exponent=n.args[1]
      if(exponent.type!=='number'||!['2','3','4'].includes(exponent.value))return null
      const p=Number(exponent.value)
      return f=>{
        const x=a(f), y=combine(x,x,true)
        return p===2?y:p===3?combine(x,y,true):combine(y,y,true)
      }
    }
    if(n.args.length===1&&['complexSin','complexCos','complexSinh','complexCosh','complexExp'].includes(n.name))
      return f=>transcendental(a(f),n.name)
    if(n.args.length!==2)return null
    const b=compile(n.args[1])
    if(!b)return null
    if(n.name==='complexMultiply')return f=>combine(a(f),b(f),true)
    if(n.name==='complexAdd'||n.name==='complexSubtract')
      return f=>combine(a(f),b(f),false,n.name==='complexAdd'?1:-1)
    if(n.name==='complexDivide')return f=>combine(a(f),reciprocal(b(f)),true)
    return null
  }
  try {
    const model=compile(root)
    return model&&{history,historyWindow:fullHistory?null:historyWindow,model(f){
      const v=model(f)
      if(!v)return null
      const g=v.gradient.flatMap(b=>{
        const z=b.z.map(Math.fround)
        return [...z,(b.r+norm(add(z,b.z,-1))+1e-28)*1.00002,0]
      })
      return {gradient:g,remainder:v.r*1.00002,roundingBits:Math.ceil(Math.log2(Math.max(1,v.q)))+1}
    }}
  } catch(error) {
    if(error instanceof RangeError)return null
    throw error
  }
}

const pipelines=new WeakMap()
const shader=(history,scaled)=>/* wgsl */`
@group(0) @binding(0) var<storage,read> inputs:array<vec2f>;
@group(0) @binding(1) var<storage,read> p:array<f32>;
@group(0) @binding(2) var<storage,read_write> output:array<u32>;
${history?'@group(0) @binding(3) var<storage,read_write> past:array<vec4f>;':''}
struct State { z:vec2f, error:f32 }
fn cmul(a:vec2f,b:vec2f)->vec2f{return vec2f(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
fn extent(a:State)->f32{return length(a.z)+a.error;}
${scaled?`
fn pow2(e:i32)->f32{return bitcast<f32>(u32(e+127)<<23u);}
fn align(v:vec4f,e:i32)->State {
  let shift=i32(v.w)-e;
  let f=pow2(max(-64,shift));
  if(shift < -64){return State(vec2f(0),(length(v.xy)+v.z)*f*1.00002+1e-30);}
  return State(v.xy*f,v.z*f+1e-30);
}
`:''}
fn cell(origin:f32,delta:f32,error:f32,limit:f32)->i32 {
  let u=origin+delta;
  let margin=(error+2e-6*(1.0+abs(origin)+abs(delta)))*1.00002;
  if(u+margin<0.0||u-margin>=limit){return -1;}
  let k=floor(u-margin);
  if(u-margin<0.0||u+margin>=limit||floor(u+margin)!=k){return -2;}
  return i32(k);
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&inputs)){return;}
  let base=id.x*${2+2*SLOTS}u;output[base]=0xffffffffu;
  let pixel=inputs[id.x];let mask=u32(p[3]);let anti=p[4]!=0.0;let julia=p[5]!=0.0;
  let total=u32(p[6]);let factor=p[7];let physical=p[8];let maxIter=u32(p[2]);
  var z=State(select(vec2f(0),pixel,vec2<bool>((mask&4u)!=0u,(mask&8u)!=0u)),select(0.0,8e-7,(mask&12u)!=0u));
  var c=State(select(pixel,vec2f(0),vec2<bool>((mask&1u)!=0u,(mask&2u)!=0u)),select(8e-7,0.0,(mask&3u)==3u));
  var count=0u;var shown=0u;var runStart=0u;var runLength=0u;var runPixel=0xffffffffu;
  var uncertain=false;
  ${scaled?'var e=i32(p[9]);let initialExponent=e;':''}
  for(var n=0u;n<total;n++){
    let k=12u+n*24u;
    if(!(extent(z)<${scaled?'64.0':'1099511627776.0'})){return;}
    // 参照の脱出と標本の脱出を、実座標での差の上界から個別に確定する。
    ${scaled?`
    var escaped=false;
    if(e>=-24){
      let m=length(z.z);let r=p[10]*pow2(-min(e,64));
      let margin=(z.error+2e-6*(m+r))*1.00004+1e-25;
      if(e>64){if(!(m>margin+r)){return;}escaped=true;}
      else{if(!(abs(m-r)>margin)){return;}escaped=m>r;}
    }
    `:`
    let distance=p[k+2u];let margin=p[k+3u]+extent(z)*physical*1.00004+2e-6*abs(distance);
    if(!(abs(distance)>margin)){return;}
    let escaped=distance>0.0;
    `}
    if(escaped){
      if(anti){output[base]=0u;}
      else if(!uncertain){output[base+1u]=shown;output[base]=count;}
      return;
    }
    if(n!=0u||julia){
      if(!uncertain){
        ${scaled?`
        let relative=e-initialExponent;
        var x=-2;var y=-2;
        if(relative<=24){
          let f=factor*pow2(relative);
          x=cell(p[k],z.z.x*f,z.error*f,p[0]);y=cell(p[k+1u],-z.z.y*f,z.error*f,p[1]);
        }else{
          let inv=pow2(-min(relative,64));
          if(abs(z.z.x)*factor>(z.error*factor+(abs(p[k])+p[0]+1.0)*inv)*1.00004+1e-25){x=-1;}
          if(abs(z.z.y)*factor>(z.error*factor+(abs(p[k+1u])+p[1]+1.0)*inv)*1.00004+1e-25){y=-1;}
        }
        `:`
        let x=cell(p[k],z.z.x*factor,z.error*factor,p[0]);
        let y=cell(p[k+1u],-z.z.y*factor,z.error*factor,p[1]);
        `}
        if(x!=-1&&y!=-1){
          if(x==-2||y==-2){uncertain=true;}
          else{
            let index=u32(y)*u32(p[0])+u32(x);
            if(shown>0u&&count==runStart+runLength&&runPixel==index&&runLength<${PATTERN}u){
              runLength++;output[base+2u+2u*(shown-1u)]=runStart|((runLength-1u)<<17u);
            }else if(shown==${SLOTS}u){uncertain=true;}
            else{
              runStart=count;runLength=1u;runPixel=index;
              output[base+2u+2u*shown]=count;output[base+3u+2u*shown]=index;shown++;
            }
          }
        }
      }
      count++;
    }
    if(n==maxIter){
      if(!anti){output[base]=0u;}
      else if(!uncertain){output[base+1u]=shown;output[base]=count;}
      return;
    }
    if(n+1u==total){return;}
    var h0=State(vec2f(0),0);var h1=h0;
    ${history?`
    let window=u32(p[11]);let hbase=id.x*window;
    past[hbase+n%window]=vec4f(z.z,z.error,${scaled?'f32(e)':'0.0'});
    let at0=i32(p[k+6u]);let at1=i32(p[k+7u]);
    if(at0>=0){let h=past[hbase+u32(at0)%window];h0=${scaled?'align(h,e)':'State(h.xy,h.z)'};}
    if(at1>=0){let h=past[hbase+u32(at1)%window];h1=${scaled?'align(h,e)':'State(h.xy,h.z)'};}
    `:''}
    let values=array<State,4>(z,c,h0,h1);
    var t=0.0;var error=0.0;var next=vec2f(0);
    for(var j=0u;j<4u;j++){
      let b=k+8u+4u*j;
      let a=vec2f(p[b],p[b+1u]);let ae=p[b+2u];let v=values[j];
      let upper=extent(v);
      t=max(t,upper);
      next+=cmul(a,v.z);
      error+=length(a)*v.error+ae*upper+4e-6*(length(a)+ae)*upper;
    }
    ${scaled?`
    // この経路は参照が厳密な零、剰余がゼロのときだけ使用する。過去の指数も別に保持する。
    error=(error+p[k+5u]*pow2(-min(e-initialExponent,64))+1e-30)*1.00004;
    z=State(next,error);
    if(max(abs(z.z.x),abs(z.z.y))>16.0){
      z=State(z.z*0.00390625,z.error*0.00390625+1e-30);
      c=State(c.z*0.00390625,c.error*0.00390625+1e-30);
      e+=8;
      // 履歴を一段ずつ拡大しても有限の仮数を維持する。大きすぎる増幅は従来のCPU補正。
      if(e>128){return;}
    }
    `:`
    if(!(t*physical<0.000999)){return;}
    error=(error+p[k+4u]*t*t*physical+p[k+5u]+1e-20)*1.00004;
    z=State(next,error);
    `}
  }
}`

// 参照の各点からの変位と誤差だけを GPU で進める。元の高精度軌道と画素境界は CPU で一度準備する。
export async function prepareBuddhabrotReferenceGpu(device,opts,scene,stopped) {
  const {math,evaluate,formula,mask,c,initial,exponent,projectionFactor,radius,projectReference,outside,sample,isJulia,originAlternative}=scene
  const {maxIter,width,height,mode}=opts
  if(stopped()||!(projectionFactor>0&&projectionFactor<=32768)||exponent>=-16||
      !(radius>=1/256&&radius<=64)||!Number.isSafeInteger(maxIter)||maxIter>8192||
      Number(math.bits)>2048||maxIter<1||width>32768||height>32768)return null
  const compiled=compileBuddhabrotReferenceModel(formula,math,c,mask)
  if(!compiled||originAlternative&&!compiled.history)return null
  const reference=[], f={z:initial,c,n:0,history:[],indices:[-1,-1]}
  // f32 の非正規化数・指数アンダーフローを避けるため、物理幅は小さい側に丸めない。
  const physical=Math.max(2**exponent,2**-100)
  const point=new Float64Array(2)
  let started=performance.now(), zeroReference=true, nonlinear=false
  while(f.n<=maxIter) {
    zeroReference &&= f.z.every(v=>v===0n)
    if(originAlternative&&!zeroReference)return null
    const magnitude=norm(f.z.map(v=>toNumber(v,Number(math.bits))))
    if(!Number.isFinite(magnitude))return null
    projectReference(point,f.z)
    if(point.some(Number.isNaN))return null
    const clamp=v=>Math.max(-1e30,Math.min(1e30,v))
    const distance=magnitude-radius
    const row=[clamp(point[0]),clamp(point[1]),Math.max(-1e20,Math.min(1e20,distance)),1e-12*(1+magnitude+radius)]
    const escaped=outside(f.z)
    if(f.n===maxIter||escaped) {
      reference.push(...row,...Array(20).fill(0));break
    }
    f.history[f.n]=f.z
    f.indices.fill(-1)
    let m
    try {
      m=compiled.model(f)
    } catch(error) {
      if(error instanceof RangeError)return null
      throw error
    }
    if(!m||originAlternative&&m.remainder!==0)return null
    nonlinear ||= m.remainder!==0
    const q=Math.max(2**(m.roundingBits-Number(math.bits)-exponent),2**-100)
    if(!(q<0.001))return null
    // 24個のf32：参照投影2、脱出距離と誤差2、剰余・量子化2、履歴添字2、4個の複素微分球。
    reference.push(...row,m.remainder,q,...f.indices,...m.gradient)
    f.z=evaluate(f)
    if(!f.z)return null
    f.n++
    if(performance.now()-started>=8) {
      await new Promise(resolve=>setTimeout(resolve,0))
      if(stopped())return null
      started=performance.now()
    }
  }
  if(compiled.history&&zeroReference&&nonlinear)return null
  const length=reference.length/24
  const window=compiled.history?Math.min(length,compiled.historyWindow??length):0
  const size=window*16
  const capacity=Math.min(buddhabrotSparseCapacity(device,SLOTS),size?Math.floor(Math.min(8*1024**2,device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize)/size):4096)
  const uniforms=new Float32Array(12+reference.length)
  if(!capacity||uniforms.byteLength>Math.min(device.limits.maxStorageBufferBindingSize,device.limits.maxBufferSize))return null
  uniforms.set([width,height,maxIter,mask,Number(mode==='antibuddha'),Number(isJulia),length,projectionFactor,physical,exponent,radius,window])
  uniforms.set(reference,12)
  if(!uniforms.every(Number.isFinite))return null
  let cache=pipelines.get(device)
  if(!cache)pipelines.set(device,cache=new Map())
  const key=Number(Boolean(compiled.history))+2*Number(!!originAlternative)
  if(!cache.has(key)) {
    const module=device.createShaderModule({code:shader(Boolean(compiled.history),!!originAlternative),label:'Buddhabrot verified moving-reference trajectories'})
    cache.set(key,device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}}))
  }
  const pipeline=await cache.get(key)
  if(stopped())return null
  return prepareBuddhabrotSparseGpu(device,{
    pipeline,uniforms,capacity,width,height,slots:SLOTS,runLimit:maxIter+1,inputWords:2,coordinates:new Float32Array(capacity*2),
    scratchBytes:size*capacity,
    writeSample(target,offset,rx,ry){target.set(sample(rx,ry),offset)},
  })
}
