// 参照軌道を使わず、単精度 2 個の組で画素ごとに直接反復する経路。
// 反復番号や履歴で写像が変わる式は、参照の先頭へ戻して続けることができない。
// 必要精度が組の仮数に収まる倍率なら、参照の追加や CPU 補正なしに全画素を GPU だけで求められる。
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { canPair, historyLength, pairedFloatFunctions, pairedHistory, pairedStep, splitPair, staysPaired, widePairedStep, widePairFunctions } from './pairedFloatWgsl.mjs'
import { directLead, prefixPowers } from './rebasedPerturbation.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 画素間隔に対する丸めの比を約 1/2000 以下に保てる精度。
const MAX_PAIRED_BITS = 46
const MAX_HISTORY = 64
// 一回の投入で進める演算数の上限。
const DISPATCH_OPERATIONS = 3e12
const WORKGROUP_SIZE = 64
// 同時に動かすレーンの上限と、終わりを確かめる間隔。
const MAX_LANES = 16384, BLOCK_STEPS = 16
// 先頭を飛ばす多項式の項。一行には反復番号に続けて、点と一次の係数を組の精度で、二次以上の係数を単精度で並べる。
// 許容差から、二次の項は一次の 1/50 前後より小さい。単精度で求めても、丸めは許容差の程度に収まる。
const LEAD_DEGREE = 5, LEAD_POWERS = prefixPowers(LEAD_DEGREE), LEAD_HEAD = 8, LEAD_ROW = 13 + 2 * (LEAD_POWERS.length - 2)
const leadBend = LEAD_POWERS.slice(2).map(([i, j], k) => `  d+=vec2f(lead[k+${13 + 2 * k}u],lead[k+${14 + 2 * k}u])*(${[...Array(i).fill('x.x'), ...Array(j).fill('y.x')].join('*')});`).reverse().join('\n')

export function canRenderPaired(task) {
  if (!(task.requiredPrecision <= MAX_PAIRED_BITS) || task.trapSpec || task.periodRotation != null || task.convergenceSupersampling) return null
  const program = canPair(task.iterationFunction)
  // ゼータ関数の級数が有効範囲に収まるかは、参照軌道がないと確かめられない。
  if (!program || program.converge || program.dynamic || program.terms) return null
  return historyLength(program) <= MAX_HISTORY ? program : null
}

// bounded は、途中の値が組の範囲を越えないと分かっている式。
function shader(program, bounded) {
  return `
${pairedFloatFunctions}${bounded ? '' : widePairFunctions}
@group(0) @binding(0) var<storage,read_write> results:array<u32>;
@group(0) @binding(1) var<storage,read> params:array<f32>;
@group(0) @binding(2) var<storage,read_write> nextPixel:atomic<u32>;
// 飛ばす反復の数、行の数、画面の中央、端までの画素数の逆数に続けて、履歴に残す点と始める点を古い順に並べる。
@group(0) @binding(3) var<storage,read> lead:array<f32>;
fn leadPair(k:u32)->vec2f{return vec2f(lead[k],lead[k+1u]);}
fn leadPoint(row:u32,x:vec2f,y:vec2f)->vec4f{
  let k=${LEAD_HEAD}u+${LEAD_ROW}u*row;
  var d=vec2f(0.0);
${leadBend}
  let re=pAdd(pMul(leadPair(k+3u),x),pMul(leadPair(k+5u),y));
  let im=pAdd(pMul(leadPair(k+9u),x),pMul(leadPair(k+11u),y));
  return vec4f(pAdd(leadPair(k+1u),pAdd(re,vec2f(d.x,0.0))),pAdd(leadPair(k+7u),pAdd(im,vec2f(d.y,0.0))));
}
${pairedHistory(program)}
${pairedStep(program, 'advance')}${bounded ? '' : widePairedStep(program, 'advanceWide')}
fn axisAt(first:u32,position:f32)->vec2f{
  return pAdd(vec2f(params[first],params[first+1u]),pScale(vec2f(params[first+2u],params[first+3u]),position));
}
// 一画素を一レーンに固定すると、レーンの一組が最も長い軌道を待って空回りする。
// 標本が終わったレーンは、同じ画素の次の標本か、次の画素をすぐに始める。
@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(){
  let width=u32(params[0]);
  let height=u32(params[1]);
  let samples=u32(params[2]);
  let count=samples*samples;
  let mask=u32(params[12]);
  let bailout=params[21];
  let limit=u32(params[22]);
  let tiles=(vec2u(width,height)+7u)/8u;
  let slots=64u*tiles.x*tiles.y;
  pairGuard=bitcast<u32>(params[23]);
  var at=vec2u(0u);
  var sub=count;
  var total=0u;
  var light=0.0;
  var sign=0u;
  var running=false;
  var c:vec4f;
  var z:vec4f;
  var n=0u;
  var hit:vec4f;
  loop{
    if(!running){
      if(sub==count){
        let slot=atomicAdd(&nextPixel,1u);
        if(slot>=slots){break;}
        // 反復数の近い画素を続けて渡すため、8×8 の正方形の順に進む。
        at=8u*vec2u((slot/64u)%tiles.x,(slot/64u)/tiles.x)+vec2u(slot&7u,(slot>>3u)&7u);
        if(at.x>=width || at.y>=height){continue;}
        sub=0u;total=0u;light=0.0;sign=0u;
      }
      // 標本の位置は CPU と同じで、分割しない場合は画素の左上に置く。
      let offset=select(vec2f(0.0),(vec2f(f32(sub%samples),f32(sub/samples))+0.5)/f32(samples),params[25]>0.0);
      let point=vec4f(axisAt(4u,f32(at.x)+offset.x),axisAt(8u,f32(at.y)+params[3]+offset.y));
      c=vec4f(select(point.xy,vec2f(params[13],params[14]),(mask&1u)!=0u),select(point.zw,vec2f(params[15],params[16]),(mask&2u)!=0u));
      z=vec4f(select(vec2f(params[17],params[18]),point.xy,(mask&4u)!=0u),select(vec2f(params[19],params[20]),point.zw,(mask&8u)!=0u));
      pairWide=false;
      advanceHold(c);
      n=u32(lead[0]);
      if(n>0u){
        // 画面全体が同じ動きをする間の反復は、中央の軌道と差分の多項式から一度に求める。
        let place=vec2f(at)+vec2f(params[28],params[3]+params[29])+offset-vec2f(lead[2],lead[3]);
        let x=pScale(leadPair(4u),place.x);
        let y=pScale(leadPair(6u),place.y);
        let rows=u32(lead[1]);
        for(var k=0u;k<rows;k++){
          z=leadPoint(k,x,y);
          ${program.history ? `if(k+1u<rows){pairKeep(u32(lead[${LEAD_HEAD}u+${LEAD_ROW}u*k]),z);}` : ''}
        }
      }
      let q=dot(z.xz,z.xz);
      running=!(q>bailout);
      hit=vec4f(3.0,z.xz,q);
    }
    let fresh=!running;
    var far=false;
    let stop=select(n,min(limit,n+${BLOCK_STEPS}u),running);
    for(;n<stop;n++){
      ${program.history ? 'pairKeep(n,z);' : ''}
      let origin=z;
      ${bounded ? 'z=advance(origin,c,f32(n));' : `if(!pairWide){
        z=advance(origin,c,f32(n));
        pairWide=pairWide || pOverflowed(z);
      }
      if(pairWide){z=advanceWide(origin,c,f32(n));}`}
      let q=dot(z.xz,z.xz);
      if(max(abs(z.x),abs(z.z))>=1e20 || !(q<3e38)){far=true;running=false;break;}
      var beyond=q>bailout;
      // 円のすぐ近くでは、単精度の |z|² の刻みが画素の間隔より粗い。
      if(abs(q-bailout)<=bailout*0x1p-20){
        let gap=pSub(pAdd(pMul(z.xy,z.xy),pMul(z.zw,z.zw)),vec2f(params[26],params[27]));
        beyond=gap.x>0.0 || (gap.x==0.0 && gap.y>0.0);
      }
      if(beyond){running=false;break;}
    }
    if(!fresh && !running){hit=select(vec4f(f32(n+4u),z.xz,dot(z.xz,z.xz)),vec4f(f32(n+4u),1e20,0.0,1e30),far);}
    if(running){
      if(n<limit){continue;}
      hit=vec4f(2.0,0.0,0.0,0.0);
      running=false;
    }
    var iter=u32(hit.x);
    if(sub==0u && iter>=3u){sign=select(2u,1u,(hit.y>=0.0)==(hit.z<=0.0));}
    if(params[24]>0.0 && iter>=4u && hit.w>1.0){
      let nu=log2(log2(hit.w))-1.0;
      // 円のすぐ外の点は nu が整数に丸まる。ceil では補間色と合わず、色が 1 段ずれる。
      iter=u32(max(4.0,f32(iter)-floor(nu)));
      light+=1.0-fract(nu);
    }
    total+=iter;
    sub++;
    if(sub==count){results[at.y*width+at.x]=(total/count)|(sign<<17u)|(u32(255.0*light/f32(count))<<19u);}
  }
}`
}

const pipelines = new WeakMap()
async function pipelineFor(device, formula, program, bounded) {
  let cache = pipelines.get(device)
  if (!cache) pipelines.set(device, (cache = new Map()))
  const key = `${bounded} ${formula}`
  let pipeline = cache.get(key)
  cache.delete(key)
  if (!pipeline) {
    const module = device.createShaderModule({ code: shader(program, bounded), label: 'Paired direct iteration' })
    pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    if (cache.size >= 4) cache.delete(cache.keys().next().value)
  }
  cache.set(key, pipeline)
  return pipeline
}

export async function renderPairedDirect(device, task, program, stopped, onProgress) {
  const { w, h } = task, samples = Math.max(1, task.supersampling || 1)
  const pipeline = await pipelineFor(device, task.iterationFunction, program, staysPaired(program, task))
  if (stopped()) return null
  const rows = Math.max(1, Math.min(h, Math.floor(DISPATCH_OPERATIONS / (w * samples ** 2 * task.maxIter * program.ops.length))))
  const julia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  // 虚部は画面の下向きを正として渡されるため、符号を戻す。画素の幅は固定小数点のまま求める。
  const axis = (k, size, offset) => {
    const { scale } = task.frameTopLeft[k], start = task.frameTopLeft[k].bigInt, span = task.frameBottomRight[k].withScale(scale).bigInt - start
    const sign = k ? -1 : 1, extra = 96n
    const number = (value, bits) => {
      const high = Number(value) / 2 ** bits
      return Number.isFinite(high) ? high : Number(value >> 512n) / 2 ** (bits - 512)
    }
    const step = (span << extra) / BigInt(size)
    const first = (start << extra) + step * BigInt(offset)
    return [...splitPair(sign * number(first, scale + 96)), ...splitPair(sign * number(step, scale + 96))]
  }
  const fixed = julia ? [task.juliaRe ?? 0, task.juliaIm ?? 0] : [0, 0]
  const initial = [task.z0Real ?? task.z0?.[0] ?? 0, task.z0Imag ?? task.z0?.[1] ?? 0]
  const lead = directLead(task, program, stopped)
  if (stopped()) return null
  const params = new Float32Array(30)
  params.set([w, rows, samples, 0, ...axis(0, task.frameWidth, task.xOffset), ...axis(1, task.frameHeight, task.yOffset),
    coordinateMask(julia, task), ...splitPair(fixed[0]), ...splitPair(fixed[1]), ...splitPair(initial[0]), ...splitPair(initial[1]),
    (task.escapeRadius ?? 4) ** 2, task.maxIter, 0, Number(!!task.smooth), Number(!!task.supersampling),
    ...splitPair((task.escapeRadius ?? 4) ** 2), task.xOffset, task.yOffset])
  const values = new Int32Array(w * h), signs = new Int8Array(w * h)
  const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let completed = false
  try {
    const output = allocate(w * rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const settings = allocate(params.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const next = allocate(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const start = new Float32Array(lead ? [lead.n, lead.rows.length, ...lead.center, ...lead.reach.flatMap((v) => splitPair(1 / v)),
      ...lead.rows.flatMap(({ n, point, terms }) => [n, ...point.flatMap((v, axis) => [v, terms[axis], terms[2 + axis]].flatMap(splitPair)), ...terms.slice(4)])] : 1)
    const leading = allocate(start.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    device.queue.writeBuffer(leading, 0, start)
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [output, settings, next, leading].map((buffer, binding) => ({ binding, resource: { buffer } })),
    })
    for (let y = 0; y < h; y += rows) {
      if (stopped()) return null
      const count = Math.min(rows, h - y)
      params[1] = count
      params[3] = y
      device.queue.writeBuffer(settings, 0, params)
      const encoder = device.createCommandEncoder()
      encoder.clearBuffer(next)
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(Math.min(MAX_LANES, w * count) / WORKGROUP_SIZE))
      pass.end()
      encoder.copyBufferToBuffer(output, 0, read, 0, w * count * 4)
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ, 0, w * count * 4)
      const data = new Uint32Array(read.getMappedRange(0, w * count * 4))
      for (let i = 0, at = y * w; i < data.length; i++, at++) {
        values[at] = data[i] & 0x1ffff
        signs[at] = (data[i] >>> 17) & 3
        if (smooth) smooth[at] = data[i] >>> 19
      }
      read.unmap()
      onProgress?.('pixels', (y + count) * w, w * h)
    }
    completed = true
    return { values, signs, smooth, zreal: null, zimag: null }
  } finally {
    finish(completed)
  }
}
