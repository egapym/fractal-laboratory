import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { renderDeepOrbits } from '../customOrbitGpu.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { FxP, fromNumber } from '../fxp.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { ORBIT_PERIOD_CPU_PIXEL, renderOrbitPeriod } from '../orbitPeriod.mjs'
import { periodRefinementReasons, renderOrbitPeriodWebGPU } from '../orbitPeriodWebGPU.mjs'
import { encodeSettings } from '../settingsState.mjs'
import { withoutRebase } from './rebaseTestHelpers.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

const result = document.getElementById('result')
const views = ['deep-fold-imag', 'deep-fold-inside', 'deep-burning-ship', 'deep-fold-permalink', 'extreme-fold-permalink',
  'deep-fold-precision-edge-a', 'deep-fold-precision-edge-b']
const stopped = () => false
const common = {
  xOffset: 0, yOffset: 0, maxIter: 1000, escapeRadius: 4, smooth: true, supersampling: 0,
  fractalType: 'custom', z0Real: 0, z0Imag: 0,
}

// 同じ標本の直接計算は、共通カーネルと従来の計算の照合で共用する。
const directSamples = new Map()

async function checkDeepZoom(device, name, fallback = false) {
  const spec = renderCases[name]
  const ship = name === 'deep-burning-ship'
  const [w, h] = spec.viewportSize ?? (ship ? [1024, 640] : [1012, 636])
  const task = {
    ...common, maxIter: spec.maxIter ?? common.maxIter, w, h, frameWidth: w, frameHeight: h, iterationFunction: spec.expression,
    ...fixedZoomFrame(spec, w, h, FxP), readEscapeZ: false,
  }
  const edge = name.startsWith('deep-fold-precision-edge-')
  let gpu, prefixSteps = 0
  const writeBuffer = device.queue.writeBuffer
  try {
    if (edge) device.queue.writeBuffer = function (buffer, offset, data, ...rest) {
      if (offset === 0 && data instanceof Float32Array && data.length >= 34 &&
          data[11] === task.escapeRadius ** 2 && data[12] === task.maxIter && data[26] > 0)
        prefixSteps = Math.max(prefixSteps, data[13])
      return writeBuffer.call(this, buffer, offset, data, ...rest)
    }
    const render = () => renderCustomDeepGpu(device, task, stopped)
    gpu = await (fallback ? withoutRebase(render) : render())
  } finally {
    if (edge) device.queue.writeBuffer = writeBuffer
  }
  if (edge && fallback && prefixSteps < 600) throw new Error(name + ': did not resume the checked GPU kernel')
  if (gpu?.customCpuFallback || gpu?.values?.length !== w * h || gpu.values.includes(0))
    throw new Error(name + ': missing GPU frame or pixels')

  // 全画面の等間隔の標本に加え、以前縦縞が出た範囲を密に調べる。
  const points = []
  if (name === 'deep-fold-imag') {
    for (let y = 222; y < 350; y += 4) {
      for (let x = 400; x < 632; x += 4) points.push(y * w + x)
    }
  }
  for (let i = 0; i < w * h; i += spec.viewportSize ? 79 : 349) points.push(i)
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  // 横に 1/parts 画素ずらした直接計算。0 ならずらさない。
  function direct(parts) {
    const offset = parts ? (task.frameBottomRight[0].bigInt - task.frameTopLeft[0].bigInt) / BigInt(parts * w) : 0n
    const move = ([x, y]) => [new FxP(x.bigInt + offset, x.scale), y]
    const deep = new CustomDeepZoom({ ...task, directOnly: true,
      frameTopLeft: move(task.frameTopLeft), frameBottomRight: move(task.frameBottomRight) }, stopped)
    return cpu.renderDeepSamples({ ...task, w: points.length, h: 1 }, i =>
      deep.direct(points[i] % w, Math.floor(points[i] / w)))
  }
  const expected = directSamples.get(name) ?? direct(0)
  directSamples.set(name, expected)
  // 従来の計算は、直接計算と一致する。共通カーネルは単精度の差分なので、境界に接する画素では丸めが結果に届く。
  // 画面を 1/1000 画素ずらした変化より小さいことを確かめる。浅い倍率では差分を長く保つので、1/2000 画素の変化と比べる。
  const exact = fallback, parts = task.requiredPrecision <= 54 ? 2000 : 1000
  const jitter = exact ? null : direct(parts)
  let inside = 0
  let maxSmoothDelta = 0
  let changed = 0
  let allowed = 0
  for (const [i, pixel] of points.entries()) {
    if (expected.values[i] === 2) inside++
    const delta = Math.abs(expected.smooth[i] - gpu.smooth[pixel])
    maxSmoothDelta = Math.max(delta, maxSmoothDelta)
    const same = expected.values[i] === gpu.values[pixel] && expected.signs[i] === gpu.signs[pixel] && delta <= 1
    if (!same) changed++
    if (jitter && (expected.values[i] !== jitter.values[i] || expected.signs[i] !== jitter.signs[i] ||
      Math.abs(expected.smooth[i] - jitter.smooth[i]) > 1)) allowed++
    if (exact && !same) {
      throw new Error(`${name} at (${pixel % w}, ${Math.floor(pixel / w)}): CPU/GPU iterations ` +
        `${expected.values[i]}/${gpu.values[pixel]}, signs ${expected.signs[i]}/${gpu.signs[pixel]}, Smooth Δ${delta}`)
    }
  }
  if (!exact && changed > allowed) throw new Error(`${name}: ${changed} changed samples, 1/${parts} pixel shift changes ${allowed}`)
  if (name === 'deep-fold-inside' && inside < points.length * 0.9) throw new Error('Expected a mostly bounded frame')
  return { name, fallback, w, h, requiredPrecision: task.requiredPrecision, samples: points.length, inside, maxSmoothDelta,
    changed, allowed, prefixSteps }
}

// 中心の移動前後を直接計算と比較する。相殺を含む式の正解には整数係数を直接指定する。
async function checkInsideBounds(device) {
  const w = 16, h = 10
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const cases = []
  for (const name of ['deep-integer-cancellation', 'deep-inside-rotation', 'deep-pan-sine']) {
    const spec = renderCases[name]
    const frame = fixedZoomFrame(spec, w, h, FxP)
    for (const move of [0, 1]) {
      const offset = BigInt(move) << BigInt(frame.precision - (spec.shiftBits ?? 16))
      const shift = ([x, y]) => [new FxP(x.bigInt + offset, x.scale), y]
      const task = { ...common, ...frame, w, h, frameWidth: w, frameHeight: h, maxIter: spec.maxIter,
        iterationFunction: spec.expression, readEscapeZ: false, finalOnly: true,
        frameTopLeft: shift(frame.frameTopLeft), frameBottomRight: shift(frame.frameBottomRight) }
      const actual = await renderCustomDeepGpu(device, task, stopped)
      const formula = name === 'deep-integer-cancellation' ? '4*z+c' : spec.expression
      const direct = new CustomDeepZoom({ ...task, iterationFunction: formula, directOnly: true }, stopped)
      const expected = cpu.renderDeepSamples(task, (x, y) => direct.direct(x, y))
      for (const key of ['values', 'signs', 'smooth']) {
        if (!actual?.[key] || expected[key].some((value, i) => actual[key][i] !== value))
          throw new Error(`${name} move=${move} mismatch in ${key}`)
      }
      cases.push({ name, move, inside: actual.values.filter((n) => n === 2).length })
    }
  }
  return { name: 'inside-bounds', w, h, cases }
}

// 1e45 の分離軌道では CPU の近似を参照にせず、全サブピクセルを固定小数点で直接再計算する。
async function checkScaledQuadratic(device) {
  const w = 160, h = 90, precision = 216
  const unit = 1n << BigInt(precision), half = 2n * unit / 10n ** 45n
  const edge = sign => [new FxP(sign * half, precision), new FxP(-unit / 2n + sign * half * 9n / 16n, precision)]
  const task = { ...common, w, h, frameWidth: w, frameHeight: h, frameTopLeft: edge(-1n), frameBottomRight: edge(1n),
    precision, requiredPrecision: 162, iterationFunction: renderCases['deep-smooth-ss'].expression,
    supersampling: 2, maxIter: 256, finalOnly: true, readEscapeZ: false }
  const direct = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
  const expected = new MandelbrotCustom({ shouldStop: stopped }).renderDeepSamples(task, (x, y) => direct.direct(x, y))
  const actual = await renderCustomDeepGpu(device, task, stopped)
  if (actual?.values?.length !== w * h) throw new Error('Missing scaled quadratic GPU frame')
  let maxSmoothDelta = 0
  for (let i = 0; i < w * h; i++) {
    const delta = Math.abs(actual.smooth[i] - expected.smooth[i])
    if (actual.values[i] !== expected.values[i] || actual.signs[i] !== expected.signs[i] || !(delta <= 1)) {
      throw new Error('Scaled quadratic SS mismatch at pixel ' + i)
    }
    maxSmoothDelta = Math.max(maxSmoothDelta, delta)
  }
  return { name: 'deep-smooth-ss', w, h, requiredPrecision: 162, subpixels: 4 * w * h, maxSmoothDelta }
}

async function checkExponentBla(device) {
  const w = 19, h = 13, cpu = new MandelbrotCustom({ shouldStop: stopped })
  const variants = []
  for (const name of ['deep-ad-tail-normal-exp', 'deep-ad-tail-escape', 'deep-ad-tail-mixed', 'deep-ad-tail-extreme']) {
    const spec = renderCases[name]
    const task = { ...common, w, h, frameWidth: w, frameHeight: h, ...fixedZoomFrame(spec, w, h, FxP),
      iterationFunction: spec.expression, maxIter: spec.maxIter, supersampling: spec.supersampling ?? 0,
      z0Real: spec.z0?.[0] ?? 0, z0Imag: spec.z0?.[1] ?? 0, finalOnly: true }
    const deep = new CustomDeepZoom(task, stopped, true)
    if (!deep.references[0].bla?.blocks.some(Boolean)) throw new Error(name + ': fixture must have a later BLA')
    let uploads = 0, scaled = 0
    const counted = new Proxy(device, {
      get(target, property) {
        const value = Reflect.get(target, property, target)
        if (property !== 'queue') return typeof value === 'function' ? value.bind(target) : value
        return new Proxy(value, {
          get(queue, method) {
            const operation = Reflect.get(queue, method, queue)
            if (method !== 'writeBuffer') return typeof operation === 'function' ? operation.bind(queue) : operation
            return (...args) => {
              const data = args[2]
              if (data instanceof Float32Array && data.length > 34 && data[12] === task.maxIter &&
                  data[11] === task.escapeRadius ** 2) {
                for (let i = 34; i + 9 < data.length; i += 10) {
                  if (data[i] > 0) {
                    uploads++
                    scaled += Number(data[i + 1] < 0)
                  }
                }
              }
              return operation.apply(queue, args)
            }
          },
        })
      },
    })
    const actual = await renderCustomDeepGpu(counted, task, stopped)
    if (!uploads || (deep.exponent > 100 ? scaled !== uploads : scaled !== 0) || actual?.values?.length !== w * h)
      throw new Error(name + ': missing intermediate block or wrong radius encoding')
    const direct = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
    const expected = cpu.renderDeepSamples(task, (x, y) => direct.direct(x, y))
    for (const key of ['values', 'signs', 'smooth']) {
      if (!expected[key].every((v, i) => Object.is(v, actual[key][i])))
        throw new Error(name + ': fixed-point CPU mismatch in ' + key)
    }
    const escapes = new Set(actual.values).size
    if (name.includes('tail-mixed') || name.includes('tail-extreme')) {
      if (escapes < 2) throw new Error(name + ': expected multiple escape values')
    }
    variants.push({ name, exponent: deep.exponent, uploads, scaled, escapes, pixels: w * h })
  }
  return { name: 'exponent-bla', variants }
}

async function checkSharedOrbitRadius(device) {
  const variants = []
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  for (const name of [
    'deep-orbit-radius-period-85', 'deep-orbit-radius-period-86',
    'deep-orbit-radius-ring-85', 'deep-orbit-radius-ring-86',
    'deep-orbit-radius-period-ss2', 'deep-orbit-radius-ring-ss2', 'deep-orbit-radius-period-85 settling',
  ]) {
    const [key, settling] = name.split(' ')
    // 始点から離れた一点へ収束する式。周期を画面全体で共有できる。
    const spec = { ...renderCases[key], ...(settling && { expression: '0.5*z+0.25+c' }) }
    const [w, h] = spec.viewportSize
    const period = spec.route === 'period'
    const task = { ...common, ...fixedZoomFrame(spec, w, h, FxP), w, h, frameWidth: w, frameHeight: h,
      finalOnly: true, iterationFunction: spec.expression, maxIter: spec.maxIter, supersampling: spec.supersampling ?? 0,
      periodRotation: period ? 0 : null, showPeriodLabels: period,
      trapSpec: period ? null : { shape: 'ring', size: 0.5, mode: spec.trapMode, threshold: spec.trapThreshold },
    }
    let bytes = 0, actual
    const copy = GPUCommandEncoder.prototype.copyBufferToBuffer
    try {
      GPUCommandEncoder.prototype.copyBufferToBuffer = function (...args) {
        bytes += args[4]
        return copy.apply(this, args)
      }
      actual = await renderDeepOrbits(device, task, stopped)
    } finally {
      GPUCommandEncoder.prototype.copyBufferToBuffer = copy
    }
    const keys = period ? ['rgba', 'orbitPeriods'] : ['values', 'signs', 'smooth', 'otData']
    const compact = 8 * w * h * Math.max(1, task.supersampling) ** 2
    // 始点の近くに留まる軌道の周期は、画素ごとに求める。
    if ((period && !settling ? bytes <= compact : bytes !== compact) || !actual?.[keys[0]])
      throw new Error(name + ': unexpected full-orbit transfer or missing GPU result')
    const points = [[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1], [w >> 1, h >> 1], [w - 2, h >> 1], [w >> 1, h - 2]]
    for (const [x, y] of points) {
      const expected = await cpu.process({ ...task, w: 1, h: 1, xOffset: x, yOffset: y, directOnly: true })
      for (const key of keys) {
        const stride = key === 'rgba' ? 4 : 1
        if (!expected[key]?.every((value, i) => value === actual[key][stride * (y * w + x) + i]))
          throw new Error(name + ': reference difference in ' + key)
      }
    }
    variants.push({ name, bytes, samplesCompared: points.length })
  }
  return { name: 'shared-orbit-radius', variants }
}

async function checkPeriod(device, iterationFunction, julia = false, options = {}) {
  const { w = 800, h = 600, center = [julia ? 0 : -0.5, 0], zoom = 1, expectCpuNearPole = false, ...overrides } = options
  const point = sign => [fromNumber(center[0] + sign * 2 / zoom, 80), fromNumber(center[1] + sign * 1.5 / zoom, 80)]
  const task = {
    ...common, w, h, frameWidth: w, frameHeight: h, frameTopLeft: point(-1), frameBottomRight: point(1),
    fractalType: julia ? 'julia-custom' : 'custom', juliaRe: -0.5, juliaIm: 0,
    iterationFunction, periodRotation: 0, showPeriodLabels: true, ...overrides,
  }
  // 専用の高速化を選ぶ属性を渡さず、CPU の参照画像を作る。帯ごとにブラウザーへ制御を戻す。
  const iterate = compileIterationFunction(iterationFunction).bind(null)
  const cpu = { rgba: new Uint8ClampedArray(w * h * 4), orbitPeriods: new Uint32Array(w * h) }
  for (let y = 0; y < h; y += 8) {
    const tile = renderOrbitPeriod({ ...task, yOffset: y, h: Math.min(8, h - y) }, { shouldStop: stopped }, iterate, 1e20)
    cpu.rgba.set(tile.rgba, y * w * 4)
    cpu.orbitPeriods.set(tile.orbitPeriods, y * w)
    await new Promise(resolve => setTimeout(resolve, 0))
  }
  const counts = []
  const post = Worker.prototype.postMessage
  try {
    // 転送後にバッファが切り離されるため、送信直前に補正対象の画素だけを数える。
    let marked = 0, reasons
    Worker.prototype.postMessage = function (message, ...rest) {
      const pixels = message?.periodGpuRgba
      if (pixels) {
        for (let i = 3; i < pixels.length; i += 4) {
          if (pixels[i] !== ORBIT_PERIOD_CPU_PIXEL) continue
          marked++
          const reason = periodRefinementReasons[pixels[i - 3]]
          if (!reason) throw new Error('Unknown refinement reason: ' + pixels[i - 3])
          reasons[reason]++
        }
      }
      return post.call(this, message, ...rest)
    }
    for (const showPeriodLabels of [true, false]) {
      marked = 0
      reasons = Object.fromEntries(periodRefinementReasons.map(name => [name, 0]))
      const before = submissions
      const gpu = await renderOrbitPeriodWebGPU(device, { ...task, showPeriodLabels })
      if (submissions === before) throw new Error(`${iterationFunction} labels=${showPeriodLabels}: no GPU submission`)
      if (!showPeriodLabels && gpu.orbitPeriods != null) throw new Error('Unexpected period map')
      for (const key of showPeriodLabels ? ['rgba', 'orbitPeriods'] : ['rgba']) {
        const i = cpu[key].findIndex((value, index) => value !== gpu[key]?.[index])
        if (i !== -1 || gpu[key]?.length !== cpu[key].length) {
          throw new Error(`${iterationFunction} Julia=${julia} labels=${showPeriodLabels}: ${key} mismatch at index ${i}`)
        }
      }
      if (!expectCpuNearPole && marked >= w * h) throw new Error(iterationFunction + ': entire frame sent to CPU')
      if (expectCpuNearPole && !marked) throw new Error(iterationFunction + ': pole did not trigger CPU refinement')
      counts.push({ marked, reasons })
    }
  } finally {
    Worker.prototype.postMessage = post
  }
  if (JSON.stringify(counts[0]) !== JSON.stringify(counts[1])) throw new Error('Labels changed the correction plan')
  return { iterationFunction, julia, ...options, pixels: w * h, cpuPixelsWithLabels: counts[0].marked,
    cpuPixelsWithoutLabels: counts[1].marked, reasons: counts[0].reasons }
}

// テストと同じ座標を実際の UI で開く。表示用の丸めた数値を経由しない。
const links = document.createElement('p')
links.append('Open in the app: ')
for (const name of views) {
  const { fixedCenter, fixedZoom, fixedScale, expression, maxIter } = renderCases[name]
  const fixed = bigInt => ({ bigInt, scale: fixedScale })
  const index = functionPresets.findIndex(entry => entry.expr === expression)
  const params = encodeSettings({
    center: fixedCenter.map(fixed), zoom: fixed(fixedZoom), max_iter: maxIter ?? common.maxIter, smooth: common.smooth,
    fractalType: 'custom', iterationFunction: expression, fractalLabel: functionPresets[index]?.label || expression,
    fractalDataPresetIndex: 'preset:' + index, z0: [0, 0], escapeRadius: common.escapeRadius,
    palette: { id: 'mandelbrot', density: '1', rotate: '0' },
    controls: { gpu: true, fullres: false, 'canvas-scale': '50', supersampling: '0', 'julia-toggle': false },
  })
  const link = document.createElement('a')
  link.textContent = name
  link.href = '../index.html?params=' + encodeURIComponent(params)
  links.append(link, ' ')
}
result.before(links)

const adapter = await navigator.gpu?.requestAdapter()
if (!adapter) throw new Error('WebGPU unavailable')
const device = await adapter.requestDevice()
const report = { adapter: adapter.info.architecture, deep: [], period: [] }
const submit = device.queue.submit
let submissions = 0
device.queue.submit = function (...args) {
  submissions++
  return submit.apply(this, args)
}

async function check(group, run) {
  const before = submissions
  const row = await run()
  if (submissions === before) throw new Error('No GPU commands submitted: ' + JSON.stringify(row))
  group.push(row)
  result.textContent = 'Running…\n' + JSON.stringify(report, null, 2)
}

try {
  for (const name of views) {
    await check(report.deep, () => checkDeepZoom(device, name))
    await check(report.deep, () => checkDeepZoom(device, name, true))
  }
  await check(report.deep, () => checkInsideBounds(device))
  await check(report.deep, () => withoutRebase(() => checkSharedOrbitRadius(device)))
  if (!adapter.info.isFallbackAdapter && !/swiftshader/i.test(adapter.info.architecture)) {
    await check(report.deep, () => withoutRebase(() => checkScaledQuadratic(device)))
    await check(report.deep, () => withoutRebase(() => checkExponentBla(device)))
  }
  for (const expr of ['sin(z) + c', 'cos(z) + c', 'tan(z)^2 + c', 'exp((z^2*Im(z))) + c']) {
    await check(report.period, () => checkPeriod(device, expr))
  }
  await check(report.period, () => checkPeriod(device, 'sin(z) + c', true))
  await check(report.period, () => checkPeriod(device, 'cos(z) + c', false,
    { w: 157, h: 119, center: [-0.8, 0.2], zoom: 4, supersampling: 2, maxIter: 450 }))
  await check(report.period, () => checkPeriod(device, 'tan(z)^2 + c', true,
    { w: 111, h: 83, juliaRe: -0.25, juliaIm: 0.35, maxIter: 390 }))
  // 非対称 Julia、複数標本、残り反復の少ない場合は周期の推定をそのまま採用できない。
  await check(report.period, () => checkPeriod(device, 'exp((z^2*Im(z))) + c', true,
    { w: 95, h: 63, supersampling: 2, juliaRe: -0.7, juliaIm: 0.23, maxIter: 32 }))
  // 対称行は GPU で共用するが、片側だけに渡す倍精度補正とサブピクセル順は保持する。
  await check(report.period, () => checkPeriod(device, 'conj(z)^2+c', false,
    { w: 217, h: 161, supersampling: 2, maxIter: 256 }))
  await check(report.period, () => checkPeriod(device, 'conj(z)^2+c', true,
    { w: 95, h: 63, juliaIm: 0.23, maxIter: 65 }))
  await check(report.period, () => checkPeriod(device, '(|Re(z)| - i*|Im(z)|)^2+c', false,
    { w: 217, h: 161, center: [-0.5, 0.5], supersampling: 2, maxIter: 257 }))
  const newton = functionPresets.find(entry => entry.label === 'Newton · Cube Roots of Unity').expr
  await check(report.period, () => checkPeriod(device, newton, false, { w: 217, h: 161, maxIter: 256 }))
  await check(report.period, () => checkPeriod(device, newton, false,
    { w: 95, h: 63, center: [-0.02, 0.01], zoom: 91, supersampling: 2, maxIter: 8, expectCpuNearPole: true }))
  await check(report.period, () => checkPeriod(device, newton, true,
    { w: 95, h: 63, juliaIm: 0.23, juliaComponents: 'imag', maxIter: 48 }))
  result.textContent = 'PASS\n' + JSON.stringify(report, null, 2)
} catch (error) {
  result.textContent = 'FAIL: ' + error.stack + '\n' + JSON.stringify(report, null, 2)
  throw error
} finally {
  device.queue.submit = submit
  device.destroy()
}
