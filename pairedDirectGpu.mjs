// 参照軌道を使わず、単精度 2 個の組で画素ごとに直接反復する経路。
// 反復番号や履歴で写像が変わる式は、参照の先頭へ戻して続けることができない。
// 必要精度が組の仮数に収まる倍率なら、参照の追加や CPU 補正なしに全画素を GPU だけで求められる。
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { canPair, pairedFloatFunctions, pairedStep, splitPair } from './pairedFloatWgsl.mjs'
import { coordinateMask } from './sharedCalculations.mjs'

// 画素間隔に対する丸めの比を約 1/2000 以下に保てる精度。
const MAX_PAIRED_BITS = 46
const MAX_HISTORY = 64
// 一回の投入で進める演算数の上限。
const DISPATCH_OPERATIONS = 3e12

export function canRenderPaired(task) {
  if (!(task.requiredPrecision <= MAX_PAIRED_BITS) || task.trapSpec || task.periodRotation != null || task.convergenceSupersampling) return null
  const program = canPair(task.iterationFunction)
  if (!program || program.converge || program.dynamic) return null
  return historyLength(program) <= MAX_HISTORY ? program : null
}

// 遅延は直近の点だけ、固定した番号の参照はその点だけを残す。
const historyLength = ({ ops }) => 1 + Math.max(-1, ...ops.filter(({ kind }) => kind === 'delay').map(({ a }) => a))

function shader(program) {
  const length = historyLength(program)
  const points = [...new Set(program.ops.filter(({ kind }) => kind === 'at').map(({ a }) => a))]
  return `
${pairedFloatFunctions}
@group(0) @binding(0) var<storage,read_write> results:array<u32>;
@group(0) @binding(1) var<storage,read> params:array<f32>;
${length ? `var<private> past:array<vec4f,${length}>;` : ''}
${points.map((n) => `var<private> point${n}:vec4f;`).join('\n')}
fn pairPastAt(known:bool,index:f32,axis:u32)->vec2f{
  if(!known){return vec2f(0.0);}
  let n=u32(index);
  ${points.map((n) => `if(n==${n}u){return select(point${n}.xy,point${n}.zw,axis==1u);}`).join('\n  ')}
  ${length ? `let saved=past[n%${length}u];return select(saved.xy,saved.zw,axis==1u);` : 'return vec2f(0.0);'}
}
${pairedStep(program, 'advance')}
fn axisAt(first:u32,position:f32)->vec2f{
  return pAdd(vec2f(params[first],params[first+1u]),pScale(vec2f(params[first+2u],params[first+3u]),position));
}
fn trace(point:vec4f)->vec4f{
  let mask=u32(params[12]);
  let c=vec4f(select(point.xy,vec2f(params[13],params[14]),(mask&1u)!=0u),select(point.zw,vec2f(params[15],params[16]),(mask&2u)!=0u));
  var z=vec4f(select(vec2f(params[17],params[18]),point.xy,(mask&4u)!=0u),select(vec2f(params[19],params[20]),point.zw,(mask&8u)!=0u));
  let bailout=params[21];
  let limit=u32(params[22]);
  if(dot(z.xz,z.xz)>bailout){return vec4f(3.0,z.xz,dot(z.xz,z.xz));}
  for(var n=0u;n<limit;n++){
    ${points.map((k) => `if(n==${k}u){point${k}=z;}`).join('\n    ')}
    ${length ? `past[n%${length}u]=z;` : ''}
    z=advance(z,c,f32(n));
    let q=dot(z.xz,z.xz);
    if(max(abs(z.x),abs(z.z))>=1e20 || !(q<3e38)){return vec4f(f32(n+4u),1e20,0.0,1e30);}
    if(q>bailout){return vec4f(f32(n+4u),z.xz,q);}
  }
  return vec4f(2.0,0.0,0.0,0.0);
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id:vec3u){
  let width=u32(params[0]);
  let samples=u32(params[2]);
  if(id.x>=width || id.y>=u32(params[1])){return;}
  pairGuard=bitcast<u32>(params[23]);
  var total=0u;
  var light=0.0;
  var sign=0u;
  let count=samples*samples;
  for(var sub=0u;sub<count;sub++){
    // 標本の位置は CPU と同じで、分割しない場合は画素の左上に置く。
    let offset=select(vec2f(0.0),(vec2f(f32(sub%samples),f32(sub/samples))+0.5)/f32(samples),params[25]>0.0);
    let hit=trace(vec4f(axisAt(4u,f32(id.x)+offset.x),axisAt(8u,f32(id.y)+params[3]+offset.y)));
    var iter=u32(hit.x);
    if(sub==0u && iter>=3u){sign=select(2u,1u,(hit.y>=0.0)==(hit.z<=0.0));}
    if(params[24]>0.0 && iter>=4u && hit.w>1.0){
      let nu=log2(log2(hit.w))-1.0;
      iter=u32(max(4.0,f32(iter)+1.0-ceil(nu)));
      light+=1.0-fract(nu);
    }
    total+=iter;
  }
  results[id.y*width+id.x]=(total/count)|(sign<<17u)|(u32(255.0*light/f32(count))<<19u);
}`
}

const pipelines = new WeakMap()
async function pipelineFor(device, formula, program) {
  let cache = pipelines.get(device)
  if (!cache) pipelines.set(device, (cache = new Map()))
  let pipeline = cache.get(formula)
  cache.delete(formula)
  if (!pipeline) {
    const module = device.createShaderModule({ code: shader(program), label: 'Paired direct iteration' })
    pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    if (cache.size >= 4) cache.delete(cache.keys().next().value)
  }
  cache.set(formula, pipeline)
  return pipeline
}

export async function renderPairedDirect(device, task, program, stopped, onProgress) {
  const { w, h } = task, samples = Math.max(1, task.supersampling || 1)
  const pipeline = await pipelineFor(device, task.iterationFunction, program)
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
  const params = new Float32Array(26)
  params.set([w, rows, samples, 0, ...axis(0, task.frameWidth, task.xOffset), ...axis(1, task.frameHeight, task.yOffset),
    coordinateMask(julia, task), ...splitPair(fixed[0]), ...splitPair(fixed[1]), ...splitPair(initial[0]), ...splitPair(initial[1]),
    (task.escapeRadius ?? 4) ** 2, task.maxIter, 0, Number(!!task.smooth), Number(!!task.supersampling)])
  const values = new Int32Array(w * h), signs = new Int8Array(w * h)
  const smooth = task.smooth ? new Uint8ClampedArray(w * h) : null
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let completed = false
  try {
    const output = allocate(w * rows * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const settings = allocate(params.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [output, settings].map((buffer, binding) => ({ binding, resource: { buffer } })),
    })
    for (let y = 0; y < h; y += rows) {
      if (stopped()) return null
      const count = Math.min(rows, h - y)
      params[1] = count
      params[3] = y
      device.queue.writeBuffer(settings, 0, params)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(count / 8))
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
