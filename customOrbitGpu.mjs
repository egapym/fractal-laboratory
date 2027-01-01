import { hasCoil } from './coilFinder.mjs'
import { borrowDeepGpuScratch } from './customDeepGpuScratch.mjs'
import { CustomDeepZoom, MAX_DELTA_BITS, MAX_ITERATIONS, MAX_REFERENCE_LENGTH } from './customDeepZoom.mjs'
import { deltaShader } from './customDeltaShader.mjs'
import { compileIterationFunction } from './customFunctionParser.mjs'
import { boundedInputLimit, orbitStaysInside } from './customPerturbation.mjs'
import { fixedQuadratic, quadraticAxes, quadraticShader } from './customQuadraticGpu.mjs'
import { viewCycle } from './exactCycle.mjs'
import { MandelbrotCustom } from './mandelbrotCustom.mjs'
import { renderRebasedOrbits } from './rebasedOrbitGpu.mjs'
import { canCarryRebase, prepareCarriedRebase, RebaseCarry } from './rebasedPerturbation.mjs'
import { isBitmapTrap } from './rebasedTrap.mjs'
import { bitmapTrapVisit, calculatePixelOrbitTrap, trapSharingRange, TRAP_MODE, TRAP_SHAPE } from './orbitTrap.mjs'
import { periodSharingRadius, renderOrbitPeriod } from './orbitPeriod.mjs'
import { createOrbitTrapSupersampler } from './palette.js'

// 周期の判定で標本ごとに読み戻す点の上限。周期の長さは、この 1/3 まで調べられる。
const PERIOD_TAIL = 4096

// 差分上限で一括判定できない標本は全反復を評価し、配色に必要な点だけを読み戻す。
// 参照から離れた標本、脱出境界付近、差分が浮動小数点で扱えない標本は再計算する。
const shader = (buffered, layout) => {
  const terminal = layout === 'visit-terminal'
  const visit = layout === 'visit' || layout === 'certified-visit' || terminal
  const certified = layout === 'certified' || layout === 'certified-visit'
  return `
@group(0) @binding(0) var<storage,read> orbit:array<vec2f>;
@group(0) @binding(1) var<storage,read> params:array<f32>;
@group(0) @binding(2) var<storage,read> inputs:array<vec2f>;
@group(0) @binding(3) var<storage,read_write> outputData:array<vec2f>;
var<private> uncertain:bool;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=arrayLength(&inputs)){return;}
  let size=arrayLength(&orbit);
  ${buffered ? 'lane=id.x;lanes=arrayLength(&dynamicPast)/size;' : ''}
  let compact=params[10]>0.0;
  ${layout === 'tail' ? `let first=u32(params[12]);
  let base=id.x*(size-first+1u);` : layout === 'capture' ? `let capture=u32(params[12]);
  let base=id.x*(capture+3u);` : terminal ? 'let base=id.x*(1u+u32(params[13]));' : visit ? 'let base=id.x*2u;' : certified ? 'let base=id.x;' : 'let base=id.x*select(size+1u,1u,compact);'}
  outputData[base]=vec2f(0);
  let pixel=inputs[id.x];
  ${!visit ? `
  if(params[14]>0.0 && all(abs(pixel)<=vec2f(params[14]))){
    outputData[base]=vec2f(1);
    return;
  }` : ''}
  let dc=pixel*vec2f(params[0],params[1]);
  var d=pixel*vec2f(params[2],params[3]);
  let scale=params[4];
  let inv=params[9];
  let c=vec2f(params[5],params[6]);
  for(var n=0u;n<size;n++){
    if(n>0u){d=delta(orbit[n-1u],c,d,dc,scale,inv,n-1u,params[11]);}
    ${certified ? `if(uncertain || !all(abs(d)<=vec2f(params[7]))){return;}` : `
    if(uncertain || !(max(abs(d.x),abs(d.y))<=params[7])){return;}
    let point=orbit[n]+d*inv;
    let q=dot(point,point);
    if((q>params[8])!=(dot(orbit[n],orbit[n])>params[8])){return;}
    if(!(q<1e30) || abs(q-params[8])<=params[8]*0.00001){return;}
    ${layout === 'tail' ? 'if(n>=first){outputData[base+1u+n-first]=d;}' : layout === 'capture' ? `
    if(n<=capture){outputData[base+1u+n]=d;}
    else if(n==size-1u){outputData[base+2u+capture]=d;}` : visit ? '' : 'if(!compact){outputData[base+1u+n]=d;}'}
    `}
    ${visit ? 'if(params[12]>0.0 && n==u32(params[12])){outputData[base+1u]=d;}' : ''}
    ${terminal ? 'if(n==size-1u){outputData[base+u32(params[13])]=d;}' : ''}
  }
  outputData[base]=vec2f(1);
}`
}
// 途中の点が必要なときも、参照から分離した二次軌道を固定小数点で最後まで進める。
// 先頭に脱出情報を残し、周期判定には必要な末尾だけを転送する。
function fixedOrbitShader(fixed) {
  return (
    quadraticShader(fixed, true) +
    `
    @group(0) @binding(1) var<storage,read> params:array<f32>;
    @group(0) @binding(2) var<storage,read_write> outputData:array<vec2f>;
    var<private> base:u32;
    fn savePoint(n:u32,point:vec2f){
      let first=u32(params[4]);
      if(n>=first){outputData[base+2u+n-first]=point;}
    }
    @compute @workgroup_size(64)
    fn main(@builtin(global_invocation_id) id:vec3u){
      if(id.x>=u32(params[0])){return;}
      let samples=u32(params[1])*u32(params[1]);
      base=id.x*u32(params[5]);
      let result=trace(u32(params[6])+id.x/samples,id.x%samples);
      outputData[base]=result.xw;
      outputData[base+1u]=result.yz;
    }`
  )
}

const pipelines = new WeakMap()
const fixedPipelines = new WeakMap()

// 一度に保持する軌道を制限し、停止後にマップ中のバッファを残さない。
export async function createOrbitBatch(
  device, deep, maxBytes = 16 * 1024 ** 2, compact = false, fixed = null,
  { period = false, captureStep = 0, compactRadius = 1e-15, boundedTrap = false, bitmapVisit = 0, trapTerminal = false } = {},
) {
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
    Math.min(1e30, Math.min(ref.radius ?? 0.01, compact ? compactRadius : deep.task.fixedView ? 1e-12 : 0.01) * scale),
    deep.bailout === Infinity ? 1e30 : deep.bailout,
    scale > 2 ** 120 ? 0 : 1 / scale,
    Number(compact),
    deep.exponent,
  ])
  // 差分自体を使う捕捉点・終点や Buddhabrot の投影は省略しない。
  if (compact && !bitmapVisit && !trapTerminal && !fixed) {
    const limit = Math.min(compactRadius, ref.radius ?? 0.01)
    if (deep.program.disk || deep.program.branchBound || steps) params[14] = boundedInputLimit(deep, ref, limit)
    if (!params[14] && orbitStaysInside(deep, ref, limit)) {
      // 入力は指数を除いた画素差。両成分を制限し、検査した対角幅の2倍以内に収める。
      const span = Math.max(...deep.scaledStep.map((v, i) => Math.abs(v) * deep.size[i]))
      if (span > 0 && span < 1e8) params[14] = span * 1.01
    }
  }
  if (comparisons) params.set(comparisons, 34)
  steps?.forEach((m, i) => {
    params.set(m, 34 + i * 8)
  })
  if (!params.every(Number.isFinite)) return null
  // 周期の判定に使う末尾だけを読み戻す。脱出済みなら最後の点だけでよい。
  const periodLength = Math.min(deep.task.maxIter + 1, PERIOD_TAIL)
  const first = fixed
    ? (fixed.period ? Math.max(0, deep.task.maxIter + 1 - periodLength) : 0)
    : period && !compact ? Math.max(0, orbit.length - (ref.result[0] === 2 ? periodLength : 1)) : 0
  // 指定反復の捕捉は、その点までの軌道と通常配色用の終点だけを残す。
  const capture = !fixed && !compact && !period && Number.isInteger(captureStep) &&
    captureStep > 0 && captureStep < orbit.length - 2
  // 参照を f32 に丸めても全点が脱出境界から離れていれば、GPU は差分の上限だけを検査する。
  const safeRadius = Math.sqrt(Math.fround(deep.bailout)) * (1 - 2e-5) - 2 * compactRadius
  const certified = compact && boundedTrap && safeRadius > 0 && orbit.every(([x, y]) =>
    Math.hypot(Math.fround(x), Math.fround(y)) < safeRadius)
  const layout = trapTerminal ? 'visit-terminal' : bitmapVisit ? (certified ? 'certified-visit' : 'visit') : certified ? 'certified' : !fixed && first > 0 ? 'tail' : capture ? 'capture' : 'full'
  const stride = fixed ? 2 * (deep.task.maxIter + 3 - first) : trapTerminal ? (bitmapVisit ? 6 : 4) : bitmapVisit ? 4 : compact ? 2 :
    2 * (capture ? captureStep + 3 : orbit.length + 1 - first)
  params[12] = bitmapVisit || (capture ? captureStep : first)
  if (trapTerminal) params[13] = bitmapVisit ? 2 : 1
  if (fixed) {
    params.set([
      0,
      deep.task.supersampling || 1,
      deep.task.w,
      0,
      first,
      stride / 2,
      0,
      0,
      0,
      0,
      0,
      deep.bailout,
      deep.task.maxIter,
    ])
  }
  // 軌道の読み戻しを省く場合も、履歴の保持に必要な容量で同時実行数を制限する。
  const historyBytes = deep.bufferedHistory ? 8 * orbit.length : 0
  const capacity = Math.min(65536, Math.floor(maxBytes / Math.max(4 * stride, historyBytes)))
  if (!capacity) return null
  const cache = fixed ? fixedPipelines : pipelines
  const program = fixed ? JSON.stringify(fixed) : deep.program
  let cached = cache.get(device)
  if (cached?.program !== program || cached.historySize !== deep.historySize || cached.layout !== layout) {
    const module = device.createShaderModule({
      code: fixed
        ? fixedOrbitShader(fixed)
        : deltaShader(deep.program, deep.historySize) + shader(deep.bufferedHistory, layout),
    })
    const pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    })
    cached = { program, historySize: deep.historySize, layout, pipeline }
    cache.set(device, cached)
  }
  const { pipeline } = cached
  const { allocate, finish } = borrowDeepGpuScratch(device)
  let disposed = false, inFlight = false, usable = false
  function dispose() {
    if (disposed) return
    disposed = true
    // Stop で投入済みのバッチを破棄する場合は、結果を読んだ別のバッチと共有しない。
    finish(usable && !inFlight)
  }
  try {
    const input = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST
    const source = fixed ? quadraticAxes(deep, fixed) : new Float32Array(orbit.flat())
    const refs = allocate(source.byteLength, input)
    const settings = allocate(params.byteLength, input)
    device.queue.writeBuffer(refs, 0, source)
    device.queue.writeBuffer(settings, 0, params)
    const history = historyBytes ? allocate(capacity * historyBytes, GPUBufferUsage.STORAGE) : null
    const starts = fixed ? null : allocate(capacity * 8, input)
    const output = allocate(capacity * stride * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const read = allocate(output.size, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ)
    async function computeBatch(offsets, start = 0, count = offsets.length / 2) {
      if (!count || count > capacity) throw new RangeError('Invalid orbit batch size')
      const size = count * stride * 4
      if (fixed) {
        params[0] = count
        params[3] = Math.floor(start / deep.task.w)
        params[6] = start % deep.task.w
        device.queue.writeBuffer(settings, 0, params)
      } else device.queue.writeBuffer(starts, 0, offsets)
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: (fixed
          ? [refs, settings, output]
          : [refs, settings, starts, output, ...(history ? [history] : [])]
        ).map((buffer, binding) => ({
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
        if (fixed)
          return {
            first,
            valid: () => true,
            point: (i, n) => {
              const k = i * stride + 4 + (n - first) * 2
              return [data[k], data[k + 1]]
            },
            result: (i) => {
              const k = i * stride
              return [data[k], data[k + 1], data[k + 2], -data[k + 3]]
            },
          }
        if (bitmapVisit || trapTerminal) {
          const scale = 2 ** -deep.exponent
          return {
            valid: (i) => data[i * stride] === 1,
            selected: (i, k) => data[i * stride + 2 + k] * scale,
            terminal: (i, k) => data[i * stride + stride - 2 + k] * scale,
          }
        }
        if (layout === 'certified') return { valid: (i) => data[i * stride] === 1 }
        if (layout === 'full')
          return {
            valid: (i) => data[i * stride] === 1,
            mantissa: (i, n, k) => data[i * stride + 2 + n * 2 + k],
            offset: (i, n, k) => data[i * stride + 2 + n * 2 + k] * 2 ** -deep.exponent,
          }
        const offsetScale = 2 ** -deep.exponent
        const last = orbit.length - 1
        return {
          first,
          valid: (i) => data[i * stride] === 1,
          offset: (i, n, k) => data[i * stride + 2 +
            (capture && n === last ? captureStep + 1 : n - first) * 2 + k] * offsetScale,
        }
      } finally {
        read.unmap()
      }
    }
    async function compute(...args) {
      if (disposed || inFlight) throw new Error('Orbit batch is not available')
      inFlight = true
      usable = false
      try {
        const result = await computeBatch(...args)
        usable = true
        return result
      } finally {
        inFlight = false
      }
    }
    return { capacity, compute, dispose }
  } catch (error) {
    dispose()
    throw error
  }
}

// アニメーションの連続するフレームでは、軌道配色の表を、前のフレームの計算を持ち越して作る。
let carried = null
function carriedOrbit(deep, group, trap, stopped) {
  if (!deep.rebasable || !deep.references[0] || !canCarryRebase(deep)) return null
  carried ??= new RebaseCarry()
  carried.enter(group.id, (sharedReference) => [group.widest, group.deepest].map((view) => new CustomDeepZoom({ ...deep.task, ...view, sharedReference }, stopped, true)))
  const data = prepareCarriedRebase(deep, deep.references[0], trap, carried)
  // 途中で止まった計算は、続きに使えない。
  if (!data || stopped()) carried = null
  return data
}

export async function renderDeepOrbits(device, task, stopped, allowCompact = true, onProgress) {
  const { sharedReference, ...options } = { ...task, periodRotation: null, trapSpec: null, recordOrbit: true }
  // 一周期で閉じた参照は、GPU だけで集計する場合に使える。
  // どの画素も同じ周期に乗る画面では、軌道が閉じるまでの点だけを求めて繰り返す。
  const { cycle } = viewCycle(task) ?? {}
  if (cycle && !allowCompact) return { customCpuFallback: true }
  const { group, trapSpec: trap } = task
  const period = task.periodRotation != null
  // 周期軌道を長く回る部分は、一周分の集計を周回の数だけ足して済ませる。
  const coiled = allowCompact && !period && !cycle && !sharedReference && !group && task.coiled !== false &&
    (await hasCoil({ ...task, periodRotation: null, trapSpec: null, coiled: true }, stopped))
  if (coiled === null) return null
  const open = (coiled) => new CustomDeepZoom(cycle ? { ...options, maxIter: cycle[1], cycle } : { ...options, closeOrbit: allowCompact, sharedReference, coiled }, stopped, true)
  let deep = open(coiled)
  // 決まった反復での値は、その反復をまとめた参照からは分からない。
  const { coil } = deep.references[0]?.orbit ?? {}
  if (coil && Math.max(trap?.mode === TRAP_MODE.CAPTURE_STEP ? trap.captureStep ?? 1 : 0, trap?.startIter ?? 0) > coil.at) deep = open(false)
  let ref = deep.references[0]
  // 一本の参照で描ける式は、点を読み戻さずに GPU で集計する。
  if (allowCompact && ref && task.requiredPrecision <= MAX_DELTA_BITS && !stopped()) {
    // 画像のトラップは、画素の境目で値が跳ぶので画角ごとに調べる。
    const data = group && !group.single && trap && !cycle && !isBitmapTrap(trap) ? carriedOrbit(deep, group, trap, stopped) : null
    if (stopped()) return null
    const result = await renderRebasedOrbits(device, deep, task, stopped, onProgress, undefined, data)
    if (result || stopped()) return result
    if (ref.orbit.coil) return renderDeepOrbits(device, { ...task, coiled: false }, stopped, allowCompact, onProgress)
  }
  if (cycle) return { customCpuFallback: true }
  // 全点を読み戻す経路では、長い反復を現実的な時間とメモリーで扱えない。
  if (task.maxIter > MAX_ITERATIONS)
    return task.maxIter > MAX_REFERENCE_LENGTH ? { error: `Max iterations ${task.maxIter} is too large for this view` } : { customCpuFallback: true }
  // 読み戻す経路では、画面の中心から求めた全点を使う。
  if (ref?.orbit.period || sharedReference) {
    deep = new CustomDeepZoom(options, stopped, true)
    ref = deep.references[0]
  }
  const fullReference = ref?.result[0] === 2 && ref.orbit.length === task.maxIter + 1
  // 全反復を使う TIA は、途中の点を読み戻す代わりに厳密計算の経路へ戻す。収束式の演算列は共通カーネルだけで使う。
  if (deep.program?.converge || (allowCompact && deep.rebasable && task.trapSpec?.mode === TRAP_MODE.TIA)) return { customCpuFallback: true }
  // 深い画角でも固定の旧しきい値より、周期・配色が変わらないと確認した幅を優先する。
  // 実際の差分が旧しきい値をわずかに超えただけで、全画面の軌道を再送しない。
  const periodRadius = allowCompact && period && fullReference &&
    !task.skipTopLeft && Number.isFinite(deep.bailout) ? Math.min(1e-8, periodSharingRadius(ref.orbit, task)) : 0
  const sharePeriod = periodRadius > 0 && deep.bound * 32 < periodRadius
  // 閾値・画像セル・最終の量子化をまたがない軌道配色は、全点を転送せず参照の色を共有する。
  const samples = task.supersampling || 1
  const escapedReference = ref && !ref.result[4] && ref.result[0] === ref.orbit.length + 2 &&
    ref.orbit.length > 64 && Number.isFinite(ref.result[1]) && ref.result[1] < 1e30
  const trapRadius = allowCompact && !period &&
    (fullReference || (escapedReference && task.trapSpec?.mode !== TRAP_MODE.TIA)) && !task.skipTopLeft
    ? trapSharingRange(ref.orbit, ref.c, task.trapSpec, deep.bailout, deep.bound * 32, samples) : 0
  const legacyCompact = allowCompact && !period && fullReference && !trapRadius && deep.canReuseColor(task)
  const visit = allowCompact && !legacyCompact && !period && (fullReference || escapedReference) && !task.skipTopLeft &&
    task.maxIter >= 64 && !trapRadius ? bitmapTrapVisit(ref.orbit, task.trapSpec, deep.bailout, deep.bound * 2) : null
  const compact = legacyCompact || trapRadius > 0 || visit != null || sharePeriod
  // GPU に f32 で渡す際の丸めで、CPU が証明した半径を広げない。
  const compactRadius = legacyCompact ? 1e-15 : visit ? Math.min(visit.radius, task.fixedView ? 1e-12 : 0.01) * (1 - 1e-6) :
    trapRadius > 0 ? trapRadius * (1 - 1e-6) : periodRadius
  const captureStep = deep.bailout !== Infinity && task.trapSpec?.mode === TRAP_MODE.CAPTURE_STEP
    ? (task.trapSpec.captureStep ?? 1)
    : 0
  const bitmapVisit = visit && visit.value === undefined ? visit.index : 0
  const trapTerminal = (visit != null || trapRadius > 0) && !fullReference
  // 脱出で終わる場合は従来と同じ脱出判定と Smooth 用の終点も維持する。
  let batch = await createOrbitBatch(device, deep, undefined, compact, null, {
    period, captureStep, compactRadius, boundedTrap: (trapRadius > 0 || visit != null) && !trapTerminal, bitmapVisit, trapTerminal,
  })
  if (stopped()) {
    batch?.dispose()
    return null
  }
  const fallback = { customCpuFallback: true }
  if (!batch) return fallback
  const { w, h } = task
  const stride = samples * samples
  const visitData = visit && new Float32Array(w * h)
  let packVisit, readVisit
  if (visit) {
    const sampleTrap = () => readVisit()
    packVisit = samples > 1 ? createOrbitTrapSupersampler(task.trapSpec, { samples, dr: 1, di: 1, sampleTrap }) : sampleTrap
  }
  let pixels = Math.floor(batch.capacity / stride)
  let fixed = false
  // TIA の大きい脱出半径まで、二次式は GPU の最終点から残りの反復だけ進められる。
  const tiaTail =
    task.trapSpec?.mode === 'tia' && deep.quadratic && deep.bailout >= 16
      ? compileIterationFunction(task.iterationFunction)
      : null
  const renderer = new MandelbrotCustom({ shouldStop: stopped })
  renderer.escapeRadius = deep.bailout === Infinity ? Infinity : (task.escapeRadius ?? 4)
  const escapePoint = (re, im) => [ref.result[0], re * re + im * im, re, -im]
  const out = compact && !trapTerminal
    ? null
    : period
      ? { rgba: new Uint8ClampedArray(w * h * 4), orbitPeriods: task.showPeriodLabels ? new Uint32Array(w * h) : null }
      : {
          values: new Int32Array(w * h),
          signs: new Int8Array(w * h),
          smooth: task.smooth ? new Uint8ClampedArray(w * h) : null,
          otData: visitData ?? new Float32Array(w * h),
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
      const offsets = fixed ? null : new Float32Array(count * 2)
      if (!fixed)
        for (let i = 0; i < count; i++) {
          const pixel = Math.floor(i / stride)
          const dx = samples > 1 ? ((i % samples) + 0.5) / samples : 0
          const dy = samples > 1 ? ((Math.floor(i / samples) % samples) + 0.5) / samples : 0
          offsets[2 * i] = ((pixel % width) + left + dx - ref.x) * deep.scaledStep[0]
          offsets[2 * i + 1] = (Math.floor(pixel / width) + y + dy - ref.y) * deep.scaledStep[1]
        }
      const data = await batch.compute(offsets, start, count)
      if (stopped()) return null
      let needsCpu = 0
      for (let i = 0; i < count; i++) if (!data.valid(i)) needsCpu++
      if (compact) {
        if (needsCpu) return renderDeepOrbits(device, task, stopped, false, onProgress)
        if (bitmapVisit) {
          const [re, im] = ref.orbit[bitmapVisit]
          let i = 0
          readVisit = () => {
            const value = visit.readPoint(re + data.selected(i, 0), im + data.selected(i, 1))
            i++
            return value
          }
          for (let p = start; p < start + width * height; p++) visitData[p] = packVisit(0, 0)
        }
        if (trapTerminal) {
          const [re, im] = ref.orbit.at(-1)
          let i = 0
          const result = renderer.renderDeepSamples({ ...task, w: width, h: height }, () => {
            const value = escapePoint(re + data.terminal(i, 0), im + data.terminal(i, 1))
            i++
            return value
          })
          for (const key of ['values', 'signs', 'smooth']) out[key]?.set(result[key], start)
        }
        start += width * height
        continue
      }
      if (needsCpu > count / 4) {
        const config = fixedQuadratic(deep)
        if (config) {
          const next = await createOrbitBatch(device, deep, undefined, false, { ...config, period })
          if (next && next.capacity >= stride) {
            batch.dispose()
            batch = next
            pixels = Math.floor(batch.capacity / stride)
            fixed = true
            continue
          }
          next?.dispose()
        }
        if (!task.finalOnly) return fallback
      }
      const point =
        data.point ?? ((i, n) => [ref.orbit[n][0] + data.offset(i, n, 0), ref.orbit[n][1] + data.offset(i, n, 1)])
      const tile = { ...task, w: width, h: height, skipTopLeft: false }
      let cursor = 0
      const periodSource = period ? {
        direct: sample,
        availableFrom: 0,
      } : null
      function sample(x, py, _unused, callback) {
        const record = period ? callback : null
        const i = cursor++
        if (!data.valid(i)) {
          if (periodSource) periodSource.availableFrom = 0
          return deep.direct(x + left, py + y, null, record)
        }
        if (periodSource) periodSource.availableFrom = data.first ?? 0
        if (fixed) {
          const result = data.result(i)
          if (record && result[0] === 2) for (let n = data.first; n <= task.maxIter; n++) record(n, ...point(i, n))
          return result
        }
        if (record && ref.result[0] === 2) for (let n = data.first ?? 0; n < ref.orbit.length; n++) record(n, ...point(i, n))
        if (ref.result[0] === 2 || ref.result[4]) return ref.result
        const [re, im] = point(i, ref.orbit.length - 1)
        return escapePoint(re, im)
      }
      if (period) {
        const result = renderOrbitPeriod(tile, renderer.ctx, null, Infinity, periodSource)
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
          if (!data.valid(i)) return null
          const escapeValue = fixed ? data.result(i)[0] : 0
          const extend = fixed ? task.trapSpec?.mode === 'tia' && escapeValue !== 2 : shortTia
          if (extend && !tiaTail) return null
          const end = fixed ? (escapeValue === 2 ? task.maxIter : escapeValue - 3) : ref.orbit.length - 1
          let n = 0
          return (zr, zi, cr, ci) => (++n <= end ? point(i, n) : extend ? tiaTail(zr, zi, cr, ci) : [0, 0, true])
        }
        out.otData.set(renderer.deepTraps(tile, deep, replay, y, left), start)
      }
      // 省転送版は残りを検証できず全体を再試行することがあるため、途中率は出さない。
      start += width * height
      onProgress?.('pixels', start, w * h)
    }
    if (visit) {
      if (!bitmapVisit) {
        readVisit = () => visit.value
        visitData.fill(packVisit(0, 0))
      }
      return trapTerminal ? out : { ...renderer.insideTile(task), otData: visitData }
    }
    if (trapRadius > 0) {
      const trap = task.trapSpec
      let n = 0
      const value = calculatePixelOrbitTrap(...ref.c, ...ref.orbit[0],
        () => ref.orbit[++n] ?? [0, 0, true], task.maxIter, trap, renderer.escapeRadius, -1)
      const bitmap = trap.shape === TRAP_SHAPE.BITMAP && trap.mode !== TRAP_MODE.TIA
      const packed = bitmap && samples > 1
        ? createOrbitTrapSupersampler(trap, { samples, dr: 1, di: 1, sampleTrap: () => value })(0, 0)
        : value
      if (trapTerminal) {
        out.otData.fill(packed)
        return out
      }
      return { ...renderer.insideTile(task), otData: new Float32Array(w * h).fill(packed) }
    }
    return compact ? renderer.uniformOrbit(task, deep, ref.orbit) : out
  } finally {
    batch.dispose()
  }
}
