import { CustomDeepZoom, MAX_DELTA_BITS } from './customDeepZoom.mjs'
import { deltaShader } from './customDeltaShader.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { renderOrbitPeriod } from './orbitPeriod.mjs'

// 途中の軌道が必要なモードは BLA を使わず、全反復の差分を一定のメモリ量で読み戻す。
// 参照から離れた標本、脱出境界付近、差分が浮動小数点で扱えない標本は再計算する。
const shader = `
@group(0) @binding(0) var<storage,read> orbit:array<vec2f>;
@group(0) @binding(1) var<storage,read> params:array<f32>;
@group(0) @binding(2) var<storage,read> inputs:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> outputData:array<vec2f>;
var<private> uncertain:bool;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&inputs)){return;}
  let size=arrayLength(&orbit);
  let compact=params[10]>0.0;
  let base=id.x*select(size+1u,1u,compact);
  outputData[base]=vec2f(0);
  let pixel=inputs[id.x];
  let dc=pixel*vec2f(params[0],params[1]);
  var d=pixel*vec2f(params[2],params[3]);
  let scale=params[4];
  let inv=params[9];
  let c=vec2f(params[5],params[6]);
  for(var n=0u;n<size;n++){
    if(n>0u){d=delta(orbit[n-1u],c,d,dc,scale,inv,n-1u,params[11]);}
    if(uncertain || !(max(abs(d.x),abs(d.y))<=params[7])){return;}
    let point=orbit[n]+d*inv;
    let q=dot(point,point);
    if((q>params[8])!=(dot(orbit[n],orbit[n])>params[8])){return;}
    if(!(q<1e30) || abs(q-params[8])<=params[8]*0.00001){return;}
    if(!compact){outputData[base+1u+n]=d;}
  }
  outputData[base]=vec2f(1);
}`
const pipelines = new WeakMap()

// 一度に保持する軌道を制限し、停止後にマップ中のバッファを残さない。
export async function createOrbitBatch(device, deep, maxBytes = 16 * 1024 ** 2, compact = false) {
  const ref = deep.references[0]
  if (!ref || deep.task.requiredPrecision > MAX_DELTA_BITS || deep.stopped()) return null
  const { orbit, c, steps } = ref
  const scale = 2 ** Math.min(160, deep.exponent)
  const comparisons = deep.comparisonData(orbit)
  const params = new Float32Array(34 + (comparisons?.length ?? 0) + (steps?.length ?? 0) * 8)
  const mask = deep.mask
  params.set([
    Number(!(mask & 1)),
    Number(!(mask & 2)),
    Number(!!(mask & 4)),
    Number(!!(mask & 8)),
    Math.min(scale, 2 ** 120),
    ...c,
    Math.min(1e30, Math.min(ref.radius ?? 0.01, compact ? 1e-15 : deep.task.fixedView ? 1e-12 : 0.01) * scale),
    deep.bailout === Infinity ? 1e30 : deep.bailout,
    scale > 2 ** 120 ? 0 : 1 / scale,
    Number(compact),
    deep.exponent,
  ])
  if (comparisons) params.set(comparisons, 34)
  steps?.forEach((m, i) => {
    params.set(m, 34 + i * 8)
  })
  if (!params.every(Number.isFinite)) return null
  const stride = compact ? 2 : 2 * (orbit.length + 1)
  const capacity = Math.min(65536, Math.floor(maxBytes / (4 * stride)))
  if (!capacity) return null
  let cached = pipelines.get(device)
  if (cached?.program !== deep.program || cached.historySize !== deep.historySize) {
    const module = device.createShaderModule({ code: deltaShader(deep.program, deep.historySize) + shader })
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
    cached = { program: deep.program, historySize: deep.historySize, pipeline }
    pipelines.set(device, cached)
  }
  const { pipeline } = cached
  const buffers = []
  const dispose = () => {
    for (const buffer of buffers) buffer.destroy()
  }
  function allocate(size, usage) {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  try {
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const refs = allocate(orbit.length * 8, input)
    const settings = allocate(params.byteLength, input)
    device.queue.writeBuffer(refs, 0, new Float32Array(orbit.flat()))
    device.queue.writeBuffer(settings, 0, params)
    const starts = allocate(capacity * 8, input)
    const output = allocate(capacity * stride * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    async function compute(offsets) {
      const count = offsets.length / 2
      if (!count || count > capacity) throw new RangeError('Invalid orbit batch size')
      const size = count * stride * 4
      device.queue.writeBuffer(starts, 0, offsets)
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [refs, settings, starts, output].map((buffer, binding) => ({
          binding,
          resource: { buffer, size: buffer === starts ? offsets.byteLength : buffer.size },
        })),
      })
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      pass.setPipeline(pipeline)
      pass.setBindGroup(0, group)
      pass.dispatchWorkgroups(Math.ceil(count / 64))
      pass.end()
      encoder.copyBufferToBuffer(output, 0, read, 0, size)
      device.queue.submit([encoder.finish()])
      await read.mapAsync(GPUMapMode.READ, 0, size)
      try {
        const data = new Float32Array(read.getMappedRange(0, size)).slice()
        return {
          valid: (i) => data[i * stride] === 1,
          mantissa: (i, n, k) => data[i * stride + 2 + n * 2 + k],
          offset: (i, n, k) => data[i * stride + 2 + n * 2 + k] * 2 ** -deep.exponent,
        }
      } finally {
        read.unmap()
      }
    }
    return { capacity, compute, dispose }
  } catch (error) {
    dispose()
    throw error
  }
}

export async function renderDeepOrbits(device, task, stopped, allowCompact = true) {
  const deep = new CustomDeepZoom({ ...task, periodRotation: null, trapSpec: null, recordOrbit: true }, stopped, true)
  const ref = deep.references[0]
  // 全点が参照に十分近ければ軌道そのものの転送を省く。外れた場合は通常の軌道バッチで再試行する。
  const compact =
    allowCompact && deep.canReuseColor(task) && ref?.result[0] === 2 && ref.orbit.length === task.maxIter + 1
  const batch = await createOrbitBatch(device, deep, undefined, compact)
  if (stopped()) {
    batch?.dispose()
    return null
  }
  const fallback = { customCpuFallback: true }
  if (!batch) return fallback
  const { w, h } = task
  const samples = task.supersampling || 1
  const stride = samples * samples
  const pixels = Math.floor(batch.capacity / stride)
  const period = task.periodRotation != null
  const renderer = new MandelbrotCustom({ shouldStop: stopped })
  renderer.escapeRadius = deep.bailout === Infinity ? Infinity : (task.escapeRadius ?? 4)
  const out = compact
    ? null
    : period
      ? { rgba: new Uint8ClampedArray(w * h * 4), orbitPeriods: task.showPeriodLabels ? new Uint8Array(w * h) : null }
      : {
          values: new Int32Array(w * h),
          signs: new Int8Array(w * h),
          smooth: task.smooth ? new Uint8ClampedArray(w * h) : null,
          otData: new Float32Array(w * h),
        }
  try {
    if (!pixels || (ref.orbit.length === 1 && !ref.result[4])) return fallback
    // 一行が転送枠を超える場合もサブピクセルを分離せず横方向に分割する。
    for (let start = 0; start < w * h; ) {
      if (stopped()) return null
      const y = Math.floor(start / w),
        left = start % w
      const width = Math.min(w - left, pixels)
      const height = width === w ? Math.min(Math.floor(pixels / w), h - y) : 1
      const count = height * width * stride
      const offsets = new Float32Array(count * 2)
      for (let i = 0; i < count; i++) {
        const pixel = Math.floor(i / stride)
        const dx = samples > 1 ? ((i % samples) + 0.5) / samples : 0
        const dy = samples > 1 ? ((Math.floor(i / samples) % samples) + 0.5) / samples : 0
        offsets[2 * i] = ((pixel % width) + left + dx - ref.x) * deep.scaledStep[0]
        offsets[2 * i + 1] = (Math.floor(pixel / width) + y + dy - ref.y) * deep.scaledStep[1]
      }
      const data = await batch.compute(offsets)
      if (stopped()) return null
      let needsCpu = 0
      for (let i = 0; i < count; i++) if (!data.valid(i)) needsCpu++
      if (compact) {
        if (needsCpu) return renderDeepOrbits(device, task, stopped, false)
        start += width * height
        continue
      }
      if (needsCpu > count / 4 && !task.finalOnly) return fallback
      const point = (i, n) => [ref.orbit[n][0] + data.offset(i, n, 0), ref.orbit[n][1] + data.offset(i, n, 1)]
      const tile = { ...task, w: width, h: height, skipTopLeft: false }
      let cursor = 0
      function sample(x, py, _unused, callback) {
        const record = period ? callback : null
        const i = cursor++
        if (!data.valid(i)) return deep.direct(x + left, py + y, null, record)
        if (record && ref.result[0] === 2) for (let n = 0; n < ref.orbit.length; n++) record(n, ...point(i, n))
        if (ref.result[0] === 2 || ref.result[4]) return ref.result
        const [re, im] = point(i, ref.orbit.length - 1)
        return [ref.result[0], re * re + im * im, re, -im]
      }
      if (period) {
        const result = renderOrbitPeriod(tile, renderer.ctx, null, Infinity, { direct: sample })
        out.rgba.set(result.rgba, 4 * start)
        out.orbitPeriods?.set(result.orbitPeriods, start)
      } else {
        const result = renderer.renderDeepSamples(tile, sample)
        for (const key of ['values', 'signs', 'smooth']) out[key]?.set(result[key], start)
        cursor = 0
        // TIA は通常の脱出半径より先まで使うため、参照が途中で終われば直接計算する。
        const shortTia = task.trapSpec?.mode === 'tia' && ref.result[0] !== 2 && !ref.result[4]
        const replay = () => {
          const i = cursor++
          if (shortTia || !data.valid(i)) return null
          let n = 0
          return () => (++n < ref.orbit.length ? point(i, n) : [0, 0, true])
        }
        out.otData.set(renderer.deepTraps(tile, deep, replay, y, left), start)
      }
      start += width * height
    }
    return compact ? renderer.uniformOrbit(task, deep, ref.orbit) : out
  } finally {
    batch.dispose()
  }
}
