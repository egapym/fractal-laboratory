import { coordinateMask } from './sharedCalculations.mjs'
import { getQuadraticOrbitVariant, usesIterationHistory } from './customFunctionParser.mjs'
import { ORBIT_PERIOD_CPU_PIXEL, REPEATS, sampleAxis, TOLERANCE_SQUARED } from './orbitPeriod.mjs'
import {
  compileIterationToWGSL,
  CONVERGENCE_WGSL,
  getCustomFunctionWgslHelpers,
  wgslIterationStep,
} from './wgslCompiler.mjs'
import { createWorkerFrom, mandelbrotWorkerScript } from './workerLoader.mjs'
import { MAX_ORBIT_PERIOD, orbitPeriodRgb } from './palette.js'

const WORKGROUP_X = 8
const WORKGROUP_Y = 8
const TAIL_LENGTH = REPEATS * MAX_ORBIT_PERIOD
export const ORBIT_PERIOD_GPU_FRACTION_BITS = 48
export const ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS = 64
const pipelines = new WeakMap()
const EARLY_ITERATIONS = 8
const NEEDS_CPU = 255
const MAX_READBACK_TILES = 4
const READBACK_BATCH_BYTES = 8 * 1024 * 1024

const shaderBindings = /* wgsl */ `
struct Params {
  width: u32,
  rows: u32,
  rowOffset: u32,
  samples: u32,
  maxIter: u32,
  showLabels: u32,
  rowMapOffset: u32,
  columnMapOffset: u32,
  z0: vec4u,
  radius: vec2u,
  bailout: vec2u,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> axes: array<vec2u>;
@group(0) @binding(2) var<storage, read> colors: array<u32>;
@group(0) @binding(3) var<storage, read_write> output: array<u32>;

`

function fixedIteration(variant, mask) {
  const verifyBoundary = variant !== 'mandelbrot'
  return /* wgsl */ `
// 48 ビットの小数部を持つ符号付き固定小数点。下位・上位の順に格納する。
fn add(a: vec2u, b: vec2u) -> vec2u {
  let low = a.x + b.x;
  return vec2u(low, a.y + b.y + u32(low < a.x));
}

fn neg(a: vec2u) -> vec2u {
  return vec2u(0u - a.x, ~a.y + u32(a.x == 0u));
}

fn negative(a: vec2u) -> bool {
  return (a.y & 0x80000000u) != 0u;
}

fn magnitude(a: vec2u) -> vec2u {
  return select(a, neg(a), negative(a));
}

// 16 ビットずつに分けた部分積を桁ごとに加算する。
fn column(products: vec4u, carry: u32) -> vec2u {
  let low = products & vec4u(65535u);
  let high = products >> vec4u(16u);
  let sum = low.x + low.y + low.z + low.w + carry;
  return vec2u(sum & 65535u, high.x + high.y + high.z + high.w + (sum >> 16u));
}

fn mul(a: vec2u, b: vec2u) -> vec2u {
  let x = magnitude(a);
  let y = magnitude(b);
  let p = vec4u(x.x & 65535u, x.x >> 16u, x.y & 65535u, x.y >> 16u);
  let q = vec4u(y.x & 65535u, y.x >> 16u, y.y & 65535u, y.y >> 16u);
  let c0 = column(vec4u(p.x * q.x, 0u, 0u, 0u), 0u);
  let c1 = column(vec4u(p.x * q.y, p.y * q.x, 0u, 0u), c0.y);
  let c2 = column(vec4u(p.x * q.z, p.y * q.y, p.z * q.x, 0u), c1.y);
  let c3 = column(p * q.wzyx, c2.y);
  let c4 = column(vec4u(0u, p.y * q.w, p.z * q.z, p.w * q.y), c3.y);
  let c5 = column(vec4u(0u, 0u, p.z * q.w, p.w * q.z), c4.y);
  let c6 = p.w * q.w + c5.y;
  // 乗算結果を元のスケールに戻し、最も近い値に丸める。
  let rounded = add(vec2u(c3.x | (c4.x << 16u), c5.x | (c6 << 16u)), vec2u(u32(c2.x >= 32768u), 0u));
  return select(rounded, neg(rounded), negative(a) != negative(b));
}

fn greater(a: vec2u, b: vec2u) -> bool {
  return a.y > b.y || (a.y == b.y && a.x > b.x);
}

fn distance(a: vec2u, b: vec2u) -> f32 {
  let delta = magnitude(add(a, neg(b)));
  return f32(delta.y) * 0x1p-16 + f32(delta.x) * 0x1p-48;
}

fn periodAt(re: vec2u, im: vec2u) -> u32 {
  var zr = ${mask & 4 ? 're' : 'params.z0.xy'};
  var zi = ${mask & 8 ? 'im' : 'params.z0.zw'};
  let cr = ${mask & 1 ? 'params.z0.xy' : 're'};
  let ci = ${mask & 2 ? 'params.z0.zw' : 'im'};
  let length = min(params.maxIter + 1u, ${TAIL_LENGTH}u);
  let first = params.maxIter + 1u - length;
  var tail: array<vec4u, ${TAIL_LENGTH}>;
  for (var n = 0u; n <= params.maxIter; n++) {
    if (greater(magnitude(zr), params.radius) || greater(magnitude(zi), params.radius)) {
      return ${verifyBoundary ? `select(0u, ${NEEDS_CPU}u, n > ${EARLY_ITERATIONS}u)` : '0u'};
    }
    let rr = mul(zr, zr);
    let ii = mul(zi, zi);
    if (greater(add(rr, ii), params.bailout)) {
      return ${verifyBoundary ? `select(0u, ${NEEDS_CPU}u, n > ${EARLY_ITERATIONS}u)` : '0u'};
    }
    if (n >= first) { tail[n - first] = vec4u(zr, zi); }
    if (n == params.maxIter) { break; }
    let ri = ${variant?.startsWith('burning_ship') ? 'mul(magnitude(zr), magnitude(zi))' : 'mul(zr, zi)'};
    let doubled = add(ri, ri);
    zr = add(add(rr, neg(ii)), cr);
    zi = add(${variant === 'tricorn' || variant === 'burning_ship_conjugate' ? 'neg(doubled)' : 'doubled'}, ci);
  }
  let maxPeriod = length / ${REPEATS}u;
  for (var period = 1u; period <= maxPeriod; period++) {
    var matched = true;
    let start = length - (${REPEATS}u - 1u) * period;
    for (var j = length; j > start; j--) {
      let a = tail[j - 1u];
      let b = tail[j - 1u - period];
      let dr = distance(a.xy, b.xy);
      let di = distance(a.zw, b.zw);
      if (dr * dr + di * di > ${TOLERANCE_SQUARED}) {
        matched = false;
        break;
      }
    }
    if (matched) { return period + 1u; }
  }
  return ${verifyBoundary ? `${NEEDS_CPU}u` : '1u'};
}

`
}

function customIteration(formula, mask) {
  const history = usesIterationHistory(formula)
  const iteration = compileIterationToWGSL(formula, { orbitHistory: history })
  const step = iteration.seed
    ? wgslIterationStep({ ...iteration, tolerance: `(${iteration.tolerance}) * 0.125` }, 'z_next')
    : wgslIterationStep(iteration, 'z_next')
  return /* wgsl */ `
${getCustomFunctionWgslHelpers(iteration)}
${iteration.seed ? CONVERGENCE_WGSL : ''}
${
  history
    ? `
var<private> orbitHistory: array<vec2f, ${EARLY_ITERATIONS + 1}>;

fn orbitHistoryAt(index: f32, n: f32) -> vec2f {
  let step = max(0.0, trunc(index));
  if (!(step <= n) || (bitcast<u32>(index) & 0x7fffffffu) > 0x7f800000u) { return vec2f(0.0); }
  return orbitHistory[u32(step)];
}

fn orbitHistoryDelay(index: f32, n: f32) -> vec2f {
  let step = max(0.0, trunc(index));
  if (!(step <= n) || (bitcast<u32>(index) & 0x7fffffffu) > 0x7f800000u) { return vec2f(0.0); }
  return orbitHistory[u32(n - step)];
}
`
    : ''
}

fn periodAt(re: vec2u, im: vec2u) -> u32 {
  let point = bitcast<vec2f>(vec2u(re.x, im.x));
  let fixedPoint = bitcast<vec2f>(params.z0.xz);
  let c = vec2f(${mask & 1 ? 'fixedPoint.x' : 'point.x'}, ${mask & 2 ? 'fixedPoint.y' : 'point.y'});
  var z = vec2f(${mask & 4 ? 'point.x' : 'fixedPoint.x'}, ${mask & 8 ? 'point.y' : 'fixedPoint.y'});
  let bailout = bitcast<f32>(params.bailout.x);
  let limit = min(params.maxIter, ${EARLY_ITERATIONS}u);
  for (var iter = 0; iter <= i32(limit); iter++) {
    // GPU の丸めで周期が変わりやすい軌道や、特異点に近い軌道は CPU で再評価する。
    let bits = bitcast<vec2u>(z);
    if (any((bits & vec2u(0x7f800000u)) == vec2u(0x7f800000u)) ||
        any(abs(z) >= vec2f(1e10))) { return ${NEEDS_CPU}u; }
    ${
      iteration.seed
        ? ''
        : `let norm = dot(z, z);
    if (norm > bailout) {
      return select(${NEEDS_CPU}u, 0u, norm > bailout * 1.5 + 1e-5);
    }`
    }
    if (iter == i32(limit)) { break; }
    let n = f32(iter);
${history ? '    orbitHistory[u32(iter)] = z;' : ''}
    ${step}
    ${iteration.seed ? 'if (converged) { return 1u; }' : ''}
    z = z_next;
  }
  return ${NEEDS_CPU}u;
}
`
}

function colorShader(mirrorRows, sparseColumns) {
  return /* wgsl */ `
fn roundedMean(sum: u32, count: u32) -> u32 {
  let floor = sum / count;
  let twiceRemainder = 2u * (sum % count);
  // CPU の Uint8ClampedArray と同じく、ちょうど中間なら偶数へ丸める。
  return floor + u32(twiceRemainder > count || (twiceRemainder == count && (floor & 1u) == 1u));
}

@compute @workgroup_size(${WORKGROUP_X}, ${WORKGROUP_Y})
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= params.width || id.y >= params.rows) { return; }
  let samples = params.samples;
  let rowIndex = id.y + params.rowOffset;
  ${
    sparseColumns
      ? `let row = axes[params.rowMapOffset + rowIndex];
  let sparse = row.y != 0u;
  if (sparse && id.x >= row.y) { return; }
  var col = id.x;
  if (sparse) { col = axes[params.columnMapOffset + id.x].x; }
  let x = col * samples;
  let y = (params.width + row.x) * samples;`
      : `let x = id.x * samples;
  let row = ${mirrorRows ? 'axes[params.rowMapOffset + rowIndex].x' : 'rowIndex'};
  let y = (params.width + row) * samples;`
  }
  var pixelPeriod = 0u;
  var rgb = vec3u(0u);
  for (var sy = 0u; sy < samples; sy++) {
    for (var sx = 0u; sx < samples; sx++) {
      let period = periodAt(axes[x + sx], axes[y + sy]);
      if (period == ${NEEDS_CPU}u) {
        output[id.y * params.width + id.x] = ${ORBIT_PERIOD_CPU_PIXEL}u << 24u;
        return;
      }
      let color = colors[period];
      rgb += vec3u(color & 255u, (color >> 8u) & 255u, (color >> 16u) & 255u);
      if (params.showLabels != 0u) {
        if (sx == 0u && sy == 0u) {
          pixelPeriod = period;
        } else if (period != pixelPeriod) {
          pixelPeriod = 0u;
        }
      }
    }
  }
  let count = samples * samples;
  let alpha = select(255u, max(pixelPeriod, 1u) - 1u, params.showLabels != 0u);
  output[id.y * params.width + id.x] = roundedMean(rgb.r, count)
    | (roundedMean(rgb.g, count) << 8u) | (roundedMean(rgb.b, count) << 16u) | (alpha << 24u);
}
`
}

function getPipeline(device, variant, formula, mask, mirrorRows, sparseColumns) {
  if (!pipelines.has(device)) pipelines.set(device, new Map())
  const cache = pipelines.get(device)
  const key = JSON.stringify([variant, formula, mask, mirrorRows, sparseColumns])
  if (!cache.has(key)) {
    const iteration = variant ? fixedIteration(variant, mask) : customIteration(formula, mask)
    const module = device.createShaderModule({
      code: shaderBindings + iteration + colorShader(mirrorRows, sparseColumns),
      label: 'Orbit Period',
    })
    const pipeline = device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } })
    if (cache.size >= 8) cache.delete(cache.keys().next().value)
    cache.set(key, pipeline)
  }
  return cache.get(key)
}

function writeFixed(target, offset, value) {
  if (!Number.isFinite(value) || Math.abs(value) > 8192)
    throw new Error('Orbit Period coordinate exceeds GPU precision range')
  const fixed = BigInt(Math.round(value * 2 ** ORBIT_PERIOD_GPU_FRACTION_BITS))
  target[offset] = Number(BigInt.asUintN(32, fixed))
  target[offset + 1] = Number(fixed >> 32n)
}

export function canRenderOrbitPeriodWebGPU({ escapeRadius, max_iter: maxIter, requiredPrecision = 0 }) {
  return (
    requiredPrecision <= ORBIT_PERIOD_GPU_FRACTION_BITS &&
    maxIter < 0xffffffff &&
    escapeRadius >= 0 &&
    escapeRadius <= ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS
  )
}

export async function renderOrbitPeriodWebGPU(device, task, shouldStop = () => false, borrowWorker = () => null) {
  if (!device) throw new Error('WebGPU device unavailable')
  if (shouldStop()) return null
  const isJulia = task.fractalType === 'julia' || task.fractalType === 'julia-custom'
  const isCustom = task.fractalType === 'custom' || task.fractalType === 'julia-custom'
  const formula = task.iterationFunction || 'z*z + c'
  const variant = isCustom ? getQuadraticOrbitVariant(formula) : 'mandelbrot'
  const { w, h, frameTopLeft, frameBottomRight, xOffset, yOffset, frameWidth, frameHeight } = task
  const samples = Math.max(1, task.supersampling || 1)
  const xs = sampleAxis(frameTopLeft[0], frameBottomRight[0], xOffset, w, frameWidth, samples, false)
  const ys = sampleAxis(frameTopLeft[1], frameBottomRight[1], yOffset, h, frameHeight, samples, false)
  const axis = isCustom ? -1 : 1
  const axes = variant ? new Uint32Array(2 * (xs.length + ys.length)) : new Float32Array(2 * (xs.length + ys.length))
  const writeAxis = variant ? writeFixed : writeFloat
  xs.forEach((value, i) => writeAxis(axes, 2 * i, value))
  ys.forEach((value, i) => writeAxis(axes, 2 * (xs.length + i), axis * value))
  const mask = coordinateMask(isJulia, task)
  const conjugate = (task.juliaIm ?? 0) === 0
  // 両成分を固定した場合だけ z と -z で同じ c を使い、1反復で一致する。周期判定の末尾に初期点が入る場合は共用できない。
  const rowPlan =
    (mask & 3) === 3 && variant === 'mandelbrot' && (conjugate || task.maxIter >= TAIL_LENGTH)
      ? planJuliaRows(axes, w, h, samples, conjugate)
      : null
  const renderHeight = rowPlan?.rows.length ?? h
  const pipeline = await getPipeline(
    device,
    variant,
    variant ? null : formula,
    mask,
    !!rowPlan,
    !!rowPlan?.columns?.length,
  )
  if (shouldStop()) return null
  const colors = Uint32Array.from({ length: MAX_ORBIT_PERIOD + 2 }, (_, i) => {
    const [r, g, b] = orbitPeriodRgb(i - 1, task.periodRotation, task.periodStyle)
    return r | (g << 8) | (b << 16)
  })
  // 反復回数とサンプル数に合わせて分割し、停止時には次の描画命令を送らない。
  const rows = Math.min(
    renderHeight,
    Math.max(
      1,
      Math.floor(32_000_000 / (w * samples ** 2 * (variant ? task.maxIter : Math.min(task.maxIter, EARLY_ITERATIONS)))),
    ),
  )
  const byteSize = w * rows * 4
  const tilesPerReadback = Math.max(
    1,
    Math.min(MAX_READBACK_TILES, Math.ceil(renderHeight / rows), Math.floor(READBACK_BATCH_BYTES / byteSize)),
  )
  const uniform = new Uint32Array(16)
  uniform.set([
    w,
    rows,
    0,
    samples,
    task.maxIter,
    Number(!!task.showPeriodLabels),
    axes.length / 2,
    axes.length / 2 + renderHeight,
  ])
  // vec4u のアラインメントに合わせて初期値を 32 バイト目から格納する。
  const radius = task.escapeRadius ?? 4
  if (variant && !(radius >= 0 && radius <= ORBIT_PERIOD_GPU_MAX_ESCAPE_RADIUS)) {
    throw new Error('Orbit Period escape radius exceeds GPU precision range')
  }
  const numericUniform = variant ? uniform : new Float32Array(uniform.buffer)
  writeAxis(numericUniform, 8, (isJulia ? task.juliaRe : task.z0Real) ?? 0)
  writeAxis(numericUniform, 10, -axis * ((isJulia ? task.juliaIm : task.z0Imag) ?? 0))
  writeAxis(numericUniform, 12, radius)
  writeAxis(numericUniform, 14, radius ** 2)

  const buffers = []
  const allocate = (size, usage) => {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  const rgba = new Uint8ClampedArray(w * h * 4)
  const orbitPeriods = task.showPeriodLabels ? new Uint8Array(w * h) : null
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  try {
    const rowData = rowPlan?.data
    const coordinates = allocate(
      axes.byteLength + (rowData?.byteLength ?? 0),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    )
    const palette = allocate(colors.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const output = allocate(byteSize, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC)
    const readbackRows = rows * tilesPerReadback
    const readback = allocate(
      w * Math.min(renderHeight, readbackRows) * 4,
      GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    )
    const layout = pipeline.getBindGroupLayout(0)
    const tiles = Array.from({ length: tilesPerReadback }, () => {
      const params = allocate(uniform.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST)
      const bindGroup = device.createBindGroup({
        layout,
        entries: [params, coordinates, palette, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
      })
      return { params, bindGroup }
    })
    device.queue.writeBuffer(coordinates, 0, axes)
    if (rowData) device.queue.writeBuffer(coordinates, axes.byteLength, rowData)
    device.queue.writeBuffer(palette, 0, colors)
    for (let y = 0; y < renderHeight; y += readbackRows) {
      if (shouldStop()) return null
      const count = Math.min(readbackRows, renderHeight - y)
      const encoder = device.createCommandEncoder()
      // タイルごとの出力を同じ読み戻しバッファに集め、マッピング待ちをまとめる。
      for (let row = 0; row < count; row += rows) {
        const tileRows = Math.min(rows, count - row)
        const { params, bindGroup } = tiles[row / rows]
        uniform[1] = tileRows
        uniform[2] = y + row
        device.queue.writeBuffer(params, 0, uniform)
        const pass = encoder.beginComputePass()
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, bindGroup)
        pass.dispatchWorkgroups(Math.ceil(w / WORKGROUP_X), Math.ceil(tileRows / WORKGROUP_Y))
        pass.end()
        encoder.copyBufferToBuffer(output, 0, readback, w * row * 4, w * tileRows * 4)
      }
      device.queue.submit([encoder.finish()])
      const size = w * count * 4
      await readback.mapAsync(GPUMapMode.READ, 0, size)
      const pixels = new Uint8Array(readback.getMappedRange(0, size))
      if (rowPlan) {
        const rowBytes = w * 4
        const words = new Uint32Array(rgba.buffer)
        const renderedWords = new Uint32Array(pixels.buffer)
        const { rows, mirrors, columns, sparseStart } = rowPlan
        for (let i = 0; i < count; i++) {
          const row = y + i
          if (row < sparseStart) {
            const rendered = pixels.subarray(i * rowBytes, (i + 1) * rowBytes)
            rgba.set(rendered, rows[row] * rowBytes)
            if (!columns && mirrors[row] >= 0) rgba.set(rendered, mirrors[row] * rowBytes)
          } else {
            const offset = rows[row] * w
            for (let x = 0; x < columns.length; x++) words[offset + columns[x]] = renderedWords[i * w + x]
          }
        }
      } else {
        rgba.set(pixels, y * w * 4)
      }
      readback.unmap()
    }
  } finally {
    const validation = device.popErrorScope()
    const allocation = device.popErrorScope()
    for (const buffer of buffers) buffer.destroy()
    const errors = await Promise.all([validation, allocation])
    const failure = errors.find(Boolean)
    if (failure) throw new Error(failure.message)
  }
  if (shouldStop()) return null
  if (rowPlan?.oppositeColumns) {
    const words = new Uint32Array(rgba.buffer)
    const { rows, mirrors, oppositeColumns, sparseStart } = rowPlan
    for (let i = 0; i < sparseStart; i++) {
      if (mirrors[i] < 0) continue
      const source = rows[i] * w
      const target = mirrors[i] * w
      for (let x = 0; x < w; x++) {
        const opposite = oppositeColumns[x]
        if (opposite >= 0) words[target + opposite] = words[source + x]
      }
    }
  }
  let needsCpu = 0
  const markedRows = variant === 'mandelbrot' ? null : new Uint32Array(h)
  if (orbitPeriods || variant !== 'mandelbrot') {
    for (let y = 0; y < h; y++) {
      let marked = 0
      for (let i = y * w; i < (y + 1) * w; i++) {
        const alpha = 4 * i + 3
        if (rgba[alpha] === ORBIT_PERIOD_CPU_PIXEL) {
          marked++
        } else if (orbitPeriods) {
          orbitPeriods[i] = rgba[alpha]
          rgba[alpha] = 255
        }
      }
      if (markedRows) {
        markedRows[y] = marked
        needsCpu += marked
      }
    }
  }
  return needsCpu
    ? refineOnCpu(task, rgba, orbitPeriods, markedRows, needsCpu, shouldStop, borrowWorker)
    : { rgba, orbitPeriods }
}

function oppositeJuliaSample(axes, start, index, candidate, samples) {
  for (let i = 0; i < samples; i++) {
    const a = 2 * (start + index * samples + i)
    const b = 2 * (start + candidate * samples + samples - i - 1)
    const low = axes[a]
    const oppositeLow = -low >>> 0
    const oppositeHigh = (~axes[a + 1] + Number(low === 0)) >>> 0
    if (axes[b] !== oppositeLow || axes[b + 1] !== oppositeHigh) return false
  }
  return true
}

function planJuliaRows(axes, width, height, samples, conjugate) {
  const rows = []
  const mirrors = []
  const covered = new Uint8Array(height)
  const lastOpposite = samples === 1 ? height : height - 1
  for (let y = 0; y < height; y++) {
    if (covered[y]) continue
    const opposite = lastOpposite - y
    const paired = opposite > y && opposite < height && oppositeJuliaSample(axes, width * samples, y, opposite, samples)
    rows.push(y)
    mirrors.push(paired ? opposite : -1)
    if (paired) covered[opposite] = 1
  }
  if (rows.length === height) return null
  const sparseStart = rows.length
  let columns = null
  let oppositeColumns = null
  if (!conjugate) {
    // 複素数 c では、共用できない列だけを対称側の行で再計算する。
    columns = []
    oppositeColumns = new Int32Array(width).fill(-1)
    const lastColumn = samples === 1 ? width : width - 1
    for (let x = 0; x < width; x++) {
      const opposite = lastColumn - x
      if (opposite >= 0 && opposite < width && oppositeJuliaSample(axes, 0, x, opposite, samples)) {
        oppositeColumns[x] = opposite
      } else columns.push(x)
    }
    if (columns.length >= width * 0.75) return null
    if (columns.length) rows.push(...mirrors.filter((y) => y >= 0))
  }
  const data = new Uint32Array(2 * (rows.length + (columns?.length ?? 0)))
  rows.forEach((row, i) => {
    data[2 * i] = row
    if (i >= sparseStart) data[2 * i + 1] = columns.length
  })
  columns?.forEach((col, i) => {
    data[2 * (rows.length + i)] = col
  })
  return { rows, mirrors, data, columns, oppositeColumns, sparseStart }
}

function writeFloat(target, offset, value) {
  target[offset] = value
}

async function refineOnCpu(task, rgba, orbitPeriods, markedRows, markedPixels, shouldStop, borrowWorker) {
  const { w, h } = task
  const samples = Math.max(1, task.supersampling || 1)
  const workerCount = Math.min(h, navigator.hardwareConcurrency || 4, Math.ceil((markedPixels * samples ** 2) / 12_000))
  // 密度を目安に小分けし、各ワーカーが計算を終えた順に次の帯を受け取る。
  const slices = workerCount * 3
  const bounds = [markedRows.findIndex((count) => count > 0)]
  const last = markedRows.findLastIndex((count) => count > 0) + 1
  let count = 0
  for (let y = bounds[0]; y < last - 1 && bounds.length < slices; y++) {
    count += markedRows[y]
    if (count >= (markedPixels * bounds.length) / slices && markedRows[y] > 0) bounds.push(y + 1)
  }
  bounds.push(last)
  const workers = []
  const frameTopLeft = task.frameTopLeft.map((point) => point.toJSON())
  const frameBottomRight = task.frameBottomRight.map((point) => point.toJSON())
  let next = 0
  let stopped = false
  let cancel
  const cancelled = new Promise((resolve) => {
    cancel = resolve
  })
  const stopCheck = setInterval(() => {
    if (shouldStop()) cancel(null)
  }, 16)
  try {
    const jobs = Array.from({ length: Math.min(workerCount, bounds.length - 1) }, async () => {
      const lease = borrowWorker()
      const worker = lease?.worker ?? (await createWorkerFrom(mandelbrotWorkerScript))
      if (!lease) {
        if (stopped) {
          worker.terminate()
          return
        }
        workers.push(worker)
      }
      try {
        while (!stopped && !shouldStop() && next < bounds.length - 1) {
          const first = bounds[next++]
          const end = bounds[next]
          const pixels = rgba.slice(first * w * 4, end * w * 4)
          const labels = orbitPeriods?.slice(first * w, end * w)
          const answer = await new Promise((resolve, reject) => {
            let reportedError
            worker.onmessage = ({ data }) => {
              if (data.type === 'error') reportedError = new Error(data.error ?? data.message)
              // エラー通知のあとにも結果が届く。ワーカーを返すのはその結果を受け取ってから。
              else if (data.type === 'answer') {
                if (reportedError) reject(reportedError)
                else resolve(data)
              }
            }
            worker.onerror = (error) => reject(new Error(error.message))
            worker.onmessageerror = () => reject(new Error('Could not read Orbit Period Worker response'))
            worker.postMessage(
              {
                ...task,
                type: 'task',
                h: end - first,
                yOffset: task.yOffset + first,
                frameTopLeft,
                frameBottomRight,
                periodGpuRgba: pixels,
                periodGpuLabels: labels,
              },
              labels ? [pixels.buffer, labels.buffer] : [pixels.buffer],
            )
          })
          if (stopped || shouldStop()) return
          rgba.set(answer.rgba, first * w * 4)
          if (orbitPeriods) orbitPeriods.set(answer.orbitPeriods, first * w)
        }
      } finally {
        // 中断後も、実行中のタスクが応答するまでは借りたワーカーを通常描画へ返さない。
        lease?.release()
      }
    })
    return await Promise.race([cancelled, Promise.all(jobs).then(() => (shouldStop() ? null : { rgba, orbitPeriods }))])
  } finally {
    stopped = true
    clearInterval(stopCheck)
    for (const worker of workers) worker.terminate()
  }
}
