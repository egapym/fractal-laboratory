// Orbit Trap と Orbit Period を、通常配色と同じ再基準化カーネルで最後まで GPU 上で求める。
// 全反復の点を読み戻さず、画素ごとに集計した値だけを転送する。
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { renderCustomDeepGpu } from './customDeepWebGPU.mjs'
import { CustomDeepZoom, MAX_DELTA_BITS, needsCustomDeepZoom } from './customDeepZoom.mjs'
import { getQuadraticOrbitVariant } from './customFunctionParser.mjs'
import { deltaProgram } from './customPerturbation.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { ORBIT_PERIOD_CPU_PIXEL, orbitPeriodLimit } from './orbitPeriod.mjs'
import { canRenderOrbitPeriodWebGPU, refineOnCpu } from './orbitPeriodWebGPU.mjs'
import { hexColorToRgb, orbitPeriodRgb } from './palette.js'
import { UNKNOWN_PERIOD } from './rebasedPeriod.mjs'
import { canRebase, prepareRebase } from './rebasedPerturbation.mjs'
import { dispatchSamples, rebasedShader, uploadRebased } from './rebasedPerturbationGpu.mjs'
import { isBitmapTrap, trapBitmap, trapParameters, trapShaderKey } from './rebasedTrap.mjs'

// 残った標本を CPU の固定小数点で補う上限。反復数との積で決める。
const REPAIR_ITERATIONS = 2 ** 20
const MAX_REFERENCES = 32

const trapPixel = (image) => `
${image ? `
// 画像の色は標本ごとに背景へ重ねてから平均する。
fn imageColor(value:f32)->vec3f{
  let shade=u32(params[46]);
  let back=vec3f(f32(shade>>16u),f32((shade>>8u)&255u),f32(shade&255u));
  if(!(value< -0.5)){return back;}
  let code=u32(-value-1.0);
  let uv=vec2f(f32(code/4096u),f32(code%4096u))/4095.0;
  let size=vec2u(u32(params[42]),u32(params[43]));
  let cell=min(vec2u(uv*vec2f(size)),size-1u);
  let color=bitmap[cell.y*size.x+cell.x];
  let alpha=color>>24u;
  if(alpha<10u){return back;}
  let front=vec3f(f32(color&255u),f32((color>>8u)&255u),f32((color>>16u)&255u));
  return select(floor(mix(back,front,f32(alpha)/255.0)+0.5),front,alpha==255u);
}` : ''}
fn pixel(thread:u32,index:u32,count:u32){
  var total=0u;
  var light=0.0;
  var sign=0u;
  var sum=${image ? 'vec3f(0.0)' : '0.0'};
  for(var sub=0u;sub<count;sub++){
    let hit=trace(index,sub);
    if(hit.x<0.0){results[2u*thread]=0u;return;}
    var iter=u32(hit.x);
    if(sub==0u && iter>=4u){sign=select(2u,1u,(hit.y>=0.0)==(hit.z<=0.0));}
    if(params[32]>0.0 && iter>=4u && hit.w>1.0){
      let nu=log2(log2(hit.w))-1.0;
      iter=u32(max(4.0,f32(iter)+1.0-ceil(nu)));
      light+=1.0-fract(nu);
    }
    total+=iter;
    sum+=${image ? 'imageColor(trapResult())' : 'trapResult()'};
  }
  results[2u*thread]=(total/count)|(sign<<17u)|(u32(255.0*light/f32(count))<<19u);
  ${image ? `
  let color=vec3u(floor(sum/f32(count)+0.5));
  let mean=(f32((color.r<<16u)|(color.g<<8u)|color.b)-16777216.0)/33554432.0;` : 'let mean=sum/f32(count);'}
  results[2u*thread+1u]=bitcast<u32>(mean);
}`

const periodPixel = `
@group(0) @binding(5) var<storage,read> colors:array<u32>;
fn roundedMean(sum:vec3u,count:u32)->vec3u{
  // CPU の Uint8ClampedArray と同じく、ちょうど中間なら偶数へ丸める。
  let whole=sum/count;
  let rest=2u*(sum%vec3u(count));
  return whole+select(vec3u(0u),vec3u(1u),(rest>vec3u(count)) | ((rest==vec3u(count)) & ((whole&vec3u(1u))==vec3u(1u))));
}
fn pixel(thread:u32,index:u32,count:u32){
  var sum=vec3u(0u);
  var label=0u;
  for(var sub=0u;sub<count;sub++){
    let hit=trace(index,sub);
    // 0 は脱出、1 は周期なし、それ以降は周期に 1 を足した値。
    let code=select(select(u32(hit.y),0u,hit.x>2.0),${UNKNOWN_PERIOD}u,hit.x<0.0);
    if(code==${UNKNOWN_PERIOD}u){results[thread]=${UNKNOWN_PERIOD << 24 >>> 0}u;return;}
    let color=colors[code];
    sum+=vec3u(color&255u,(color>>8u)&255u,(color>>16u)&255u);
    if(sub==0u){label=code;}
    if(code!=label){label=0u;}
  }
  let mean=roundedMean(sum,count);
  results[thread]=mean.r|(mean.g<<8u)|(mean.b<<16u)|((max(label,1u)-1u)<<24u);
}`

const entryPoint = `
@group(0) @binding(1) var<storage,read_write> results:array<u32>;
@group(0) @binding(2) var<storage,read> params:array<f32>;
@group(0) @binding(3) var<storage,read> retry:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=u32(params[0])){return;}
  var index=id.x;
  if(params[31]>0.0){index=retry[id.x];}
  pixel(id.x,index,u32(params[1])*u32(params[1]));
}`

const pipelines = new WeakMap()
async function pipelineFor(device, deep, hasTable, trap, period, image) {
  let cache = pipelines.get(device)
  if (!cache) pipelines.set(device, (cache = new Map()))
  const key = JSON.stringify([deep.task.iterationFunction, hasTable, trap ? trapShaderKey(trap) : period, image])
  let pipeline = cache.get(key)
  cache.delete(key)
  if (!pipeline) {
    const code = rebasedShader(deep.program, { hasTable, trap, period, extra: trap ? trapParameters(trap).length : 0 }) +
      (trap ? trapPixel(image) : periodPixel) + entryPoint
    pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    })
    if (cache.size >= 4) cache.delete(cache.keys().next().value)
  }
  cache.set(key, pipeline)
  return pipeline
}

// 周期判定は倍率によらず同じカーネルで行える。浅い画角では参照からすぐ離れ、単精度の反復と
// 縮小写像の外挿で判定する。確かめられない画素だけを CPU の倍精度へ回す。
export function canClassifyPeriod(view) {
  const formula = view.fractalType === 'mandelbrot' || view.fractalType === 'julia' ? 'z^2 + c' : view.iterationFunction
  // 通常の二次式は、48 bit 整数の専用計算が全画素を GPU だけで確定できる。
  const julia = view.fractalType === 'julia' || view.fractalType === 'julia-custom'
  if (!julia && getQuadraticOrbitVariant(formula) === 'mandelbrot' && canRenderOrbitPeriodWebGPU({ max_iter: view.maxIter, ...view })) return false
  const program = deltaProgram(formula)
  return !!program && canRebase(program, formula) && view.requiredPrecision <= MAX_DELTA_BITS &&
    (view.max_iter ?? view.maxIter) <= 100000 && (view.escapeRadius ?? 4) > 0 &&
    // 収束式の通常倍率は、既存の判定で足りる。
    (!program.converge || view.requiredPrecision > 30)
}

// 収束した画素に周期はない。収束式は通常配色と同じ描画で全画素の収束を調べ、残った画素だけを CPU で判定する。
export async function renderConvergedPeriod(device, task, stopped, borrowWorker, onProgress) {
  const { w, h } = task, samples = task.supersampling || 1
  // 標本ごとに判定が分かれる画素は、色の平均が必要になる。
  if (samples > 1) return null
  const frame = await renderCustomDeepGpu(device, { ...task, periodRotation: null, trapSpec: null, readEscapeZ: true }, stopped, onProgress)
  if (stopped() || !frame?.values) return null
  const rgba = new Uint8ClampedArray(w * h * 4), packed = new Uint32Array(rgba.buffer)
  const [r, g, b] = orbitPeriodRgb(0, task.periodRotation, task.periodStyle)
  const color = (r | (g << 8) | (b << 16) | 0xff000000) >>> 0
  const marks = new Uint32Array(h)
  let missing = 0
  for (let i = 0; i < packed.length; i++) {
    if (frame.values[i] >= 4) packed[i] = color
    else {
      packed[i] = ORBIT_PERIOD_CPU_PIXEL << 24
      marks[Math.floor(i / w)]++
      missing++
    }
  }
  if (missing > w * h / 4) return null
  const orbitPeriods = task.showPeriodLabels ? new Uint8Array(w * h) : null
  if (missing && !(await refineOnCpu(task, rgba, orbitPeriods, marks, missing, stopped, borrowWorker, undefined, null, 8))) return null
  return { rgba, orbitPeriods }
}

export async function renderRebasedPeriod(device, task, stopped, borrowWorker, onProgress) {
  const quadratic = task.fractalType === 'mandelbrot' || task.fractalType === 'julia'
  const deep = new CustomDeepZoom({
    ...task, ...(quadratic && { iterationFunction: 'z^2 + c' }), periodRotation: null, trapSpec: null, recordOrbit: true,
  }, stopped, true)
  return stopped() ? null : renderRebasedOrbits(device, deep, task, stopped, onProgress, borrowWorker)
}

// 対応しない条件と、確定できない画素が多い場合は null を返し、従来の経路に任せる。
export async function renderRebasedOrbits(device, deep, task, stopped, onProgress, borrowWorker) {
  const { w, h, trapSpec: trap } = task
  const samples = task.supersampling || 1, count = samples * samples
  const period = task.periodRotation != null ? orbitPeriodLimit(task.periodStyle, task.maxIter) : 0
  const bitmap = trap ? trapBitmap(trap) : null
  if (!deep.rebasable || !deep.references[0] || deep.bailout === Infinity || (!period && (!trap || task.periodRotation != null)))
    return null
  // 画像が未設定の Bitmap は、標本の合成だけが特別な値になる。
  if (trap && isBitmapTrap(trap) && !bitmap) return null
  const image = !!bitmap && samples > 1
  const colors = trap ? trapParameters(trap) : []
  if (bitmap) {
    const [r, g, b] = hexColorToRgb(trap.bitmapBackgroundColor)
    colors[12] = r * 65536 + g * 256 + b
  }
  const words = trap ? 2 : 1
  const rows = Math.max(1, Math.min(h, Math.floor(Math.min(524288, dispatchSamples(deep)) / (w * count))))
  if (w * rows > 64 * device.limits.maxComputeWorkgroupsPerDimension) return null
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let completed = false
  const prepare = async (reference) => {
    const data = prepareRebase(deep, reference, trap)
    if (!data || stopped()) return null
    const pipeline = await pipelineFor(device, deep, data.bases.length > 0, trap, period, image)
    if (stopped()) return null
    return { pipeline, ...uploadRebased(device, allocate, deep, reference, data, colors) }
  }
  try {
    const primary = await prepare(deep.references[0])
    if (!primary) return null
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const output = allocate(w * rows * words * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    const retry = allocate(w * rows * 4, input)
    const shared = [[1, output], [3, retry]]
    const source = bitmap ?? (period ? Uint32Array.from({ length: period + 2 }, (_, i) => {
      const [r, g, b] = orbitPeriodRgb(i - 1, task.periodRotation, task.periodStyle)
      return r | (g << 8) | (b << 16)
    }) : null)
    if (source) {
      const buffer = allocate(source.byteLength, input)
      device.queue.writeBuffer(buffer, 0, source)
      shared.push([bitmap ? 6 : 5, buffer])
    }
    const bind = (kernel) => {
      kernel.group = device.createBindGroup({
        layout: kernel.pipeline.getBindGroupLayout(0),
        entries: [...kernel.entries, ...shared.map(([binding, buffer]) => ({ binding, resource: { buffer } }))],
      })
      return kernel
    }
    bind(primary)
    async function compute({ pipeline, group, settings }, y, size, indices) {
      device.queue.writeBuffer(settings, 0, new Float32Array([size, samples, w, y]))
      device.queue.writeBuffer(settings, 31 * 4, new Float32Array([indices ? 1 : 0]))
      if (indices) device.queue.writeBuffer(retry, 0, indices)
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(size / 64))
      pass.end()
      encoder.copyBufferToBuffer(output, 0, read, 0, size * words * 4)
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ, 0, size * words * 4)
      return read.getMappedRange(0, size * words * 4)
    }
    const values = trap && new Int32Array(w * h), signs = trap && new Int8Array(w * h)
    const smooth = trap && task.smooth ? new Uint8ClampedArray(w * h) : null
    const otData = trap && new Float32Array(w * h)
    const rgba = period ? new Uint8ClampedArray(w * h * 4) : null, packed = period && new Uint32Array(rgba.buffer)
    const orbitPeriods = period && task.showPeriodLabels ? new Uint8Array(w * h) : null
    const renderer = new MandelbrotCustom({ shouldStop: stopped })
    renderer.escapeRadius = task.escapeRadius ?? 4
    renderer.iterate = (x, y) => deep.direct(x, y)
    const scratch = new Float32Array(1)
    const one = { ...task, w: 1, h: 1, skipTopLeft: false }
    function repair(x, y) {
      const i = y * w + x
      renderer.calculatePixel(0, 1, 0, x, 1, 1, y, values.subarray(i), smooth?.subarray(i), signs.subarray(i), scratch, scratch, task.supersampling)
      otData[i] = renderer.deepTraps(one, deep, null, y, x)[0]
    }
    let repaired = 0
    // 倍精度で足りる画角の未確定画素は、参照を替えても判定の余裕が変わらない。
    const shallow = period > 0 && !needsCustomDeepZoom(task)
    const marks = period ? new Uint32Array(h) : null
    for (let y = 0; y < h; y += rows) {
      let kernel = primary, indices = null, size = w * Math.min(rows, h - y), missing = 0
      for (let used = 1; ; used++) {
        const data = await compute(kernel, y, size, indices)
        if (stopped()) return null
        const result = new Uint32Array(data), numbers = new Float32Array(data)
        const request = indices
        missing = 0
        for (let i = 0; i < size; i++) {
          const pixel = request ? request[i] : i, value = result[i * words], dest = y * w + pixel
          if (trap ? !value : value >>> 24 === UNKNOWN_PERIOD) {
            indices ??= new Uint32Array(size)
            indices[missing++] = pixel
          } else if (trap) {
            values[dest] = value & 0x1ffff
            signs[dest] = (value >>> 17) & 3
            if (smooth) smooth[dest] = value >>> 19
            otData[dest] = numbers[2 * i + 1]
          } else {
            packed[dest] = (value | 0xff000000) >>> 0
            if (orbitPeriods) orbitPeriods[dest] = value >>> 24
          }
        }
        read.unmap()
        if (!missing) break
        indices = indices.subarray(0, missing)
        // 参照の追加で未確定画素が減らなくなったら、残りは画素ごとに求める方が速い。
        const stalled = period > 0 && used > 2 && missing > 0.8 * size
        size = missing
        if (shallow || stalled || used >= MAX_REFERENCES || missing * count < 64) break
        const pixel = indices[Math.floor(missing / 2)], x = pixel % w, py = y + Math.floor(pixel / w)
        deep.addReference(x, py, true)
        const reference = deep.references.find((ref) => ref.x === x && ref.y === py)
        kernel = !stopped() && reference && (await prepare(reference))
        if (stopped()) return null
        if (!kernel) break
        bind(kernel)
      }
      repaired += missing * count
      if (period) {
        if (repaired > w * h * count / 4) return null
        for (let i = 0; i < missing; i++) {
          const pixel = y * w + indices[i]
          packed[pixel] = ORBIT_PERIOD_CPU_PIXEL << 24
          marks[Math.floor(pixel / w)]++
        }
      } else {
        if (repaired * task.maxIter > REPAIR_ITERATIONS && repaired > 64 && !task.finalOnly) return null
        for (let i = 0; i < missing; i++) {
          if (stopped()) return null
          repair(indices[i] % w, y + Math.floor(indices[i] / w))
        }
      }
      onProgress?.('pixels', Math.min(h, y + rows) * w, w * h)
    }
    if (period && repaired) {
      const { onUpdate, borrowTiaWorker, ...plain } = task
      // 残るのは反復の長い画素なので、一つの Worker に数十ミリ秒分以上は割り当てない。
      const batch = shallow ? Math.max(32, 2 ** 18 / task.maxIter) : 8
      // ごく少数なら、Worker とのやり取りより、その場で求める方が速い。
      if (repaired * task.maxIter <= (shallow ? 2 ** 16 : 2 ** 12)) {
        await new MandelbrotCustom({ shouldStop: stopped }).process({ ...plain, periodGpuRgba: rgba, periodGpuLabels: orbitPeriods })
        if (stopped()) return null
      } else if (!(await refineOnCpu(plain, rgba, orbitPeriods, marks, repaired / count, stopped, borrowWorker, undefined, null, batch))) return null
    }
    completed = true
    return period ? { rgba, orbitPeriods, repaired } : { values, signs, smooth, otData, repaired }
  } finally {
    finish(completed)
  }
}
