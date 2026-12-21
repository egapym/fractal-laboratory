import { renderCustomDeepGpu } from '../customDeepWebGPU.mjs'
import { CustomDeepZoom } from '../customDeepZoom.mjs'
import { compileIterationFunction } from '../customFunctionParser.mjs'
import { FxP, fromNumber } from '../fxp.mjs'
import { functionPresets } from '../functionPresets.mjs'
import { MandelbrotCustom } from '../mandelbrotCustom.mjs'
import { ORBIT_PERIOD_CPU_PIXEL, renderOrbitPeriod } from '../orbitPeriod.mjs'
import { renderOrbitPeriodWebGPU } from '../orbitPeriodWebGPU.mjs'
import { encodeSettings } from '../settingsState.mjs'
import { fixedZoomFrame, renderCases } from './renderPerformanceBrowser.mjs'

const result = document.getElementById('result')
const views = ['deep-fold-imag', 'deep-fold-inside', 'deep-burning-ship']
const stopped = () => false
const common = {
  xOffset: 0, yOffset: 0, maxIter: 1000, escapeRadius: 4, smooth: true, supersampling: 0,
  fractalType: 'custom', z0Real: 0, z0Imag: 0,
}

async function checkDeepZoom(device, name) {
  const spec = renderCases[name]
  const ship = name === 'deep-burning-ship'
  const w = ship ? 1024 : 1012
  const h = ship ? 640 : 636
  const task = {
    ...common, w, h, frameWidth: w, frameHeight: h, iterationFunction: spec.expression,
    ...fixedZoomFrame(spec, w, h, FxP), readEscapeZ: false,
  }
  const gpu = await renderCustomDeepGpu(device, task, stopped)
  if (gpu?.customCpuFallback || gpu?.values?.length !== w * h) throw new Error(name + ': missing GPU frame')

  // 全画面の等間隔の標本に加え、以前縦縞が出た範囲を密に調べる。
  const points = []
  if (name === 'deep-fold-imag') {
    for (let y = 222; y < 350; y += 4) {
      for (let x = 400; x < 632; x += 4) points.push(y * w + x)
    }
  }
  for (let i = 0; i < w * h; i += 349) points.push(i)
  const deep = new CustomDeepZoom({ ...task, directOnly: true }, stopped)
  const cpu = new MandelbrotCustom({ shouldStop: stopped })
  const expected = cpu.renderDeepSamples({ ...task, w: points.length, h: 1 }, i =>
    deep.direct(points[i] % w, Math.floor(points[i] / w)))
  let inside = 0
  let maxSmoothDelta = 0
  for (const [i, pixel] of points.entries()) {
    if (expected.values[i] === 2) inside++
    const delta = Math.abs(expected.smooth[i] - gpu.smooth[pixel])
    maxSmoothDelta = Math.max(delta, maxSmoothDelta)
    if (expected.values[i] !== gpu.values[pixel] || expected.signs[i] !== gpu.signs[pixel] || !(delta <= 1)) {
      throw new Error(`${name} at (${pixel % w}, ${Math.floor(pixel / w)}): CPU/GPU iterations ` +
        `${expected.values[i]}/${gpu.values[pixel]}, signs ${expected.signs[i]}/${gpu.signs[pixel]}, Smooth Δ${delta}`)
    }
  }
  if (name === 'deep-fold-inside' && inside < points.length * 0.9) throw new Error('Expected a mostly bounded frame')
  return { name, w, h, requiredPrecision: task.requiredPrecision, samples: points.length, inside, maxSmoothDelta }
}

async function checkPeriod(device, iterationFunction, julia = false) {
  const w = 800
  const h = 600
  const center = julia ? 0 : -0.5
  const point = sign => [fromNumber(center + sign * 2, 80), fromNumber(sign * 1.5, 80)]
  const task = {
    ...common, w, h, frameWidth: w, frameHeight: h, frameTopLeft: point(-1), frameBottomRight: point(1),
    fractalType: julia ? 'julia-custom' : 'custom', juliaRe: -0.5, juliaIm: 0,
    iterationFunction, periodRotation: 0, showPeriodLabels: true,
  }
  // 専用の高速化を選ぶ属性を渡さず、CPU の参照画像を作る。帯ごとにブラウザーへ制御を戻す。
  const iterate = compileIterationFunction(iterationFunction).bind(null)
  const cpu = { rgba: new Uint8ClampedArray(w * h * 4), orbitPeriods: new Uint8Array(w * h) }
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
    let marked = 0
    Worker.prototype.postMessage = function (message, ...rest) {
      const pixels = message?.periodGpuRgba
      if (pixels) {
        for (let i = 3; i < pixels.length; i += 4) if (pixels[i] === ORBIT_PERIOD_CPU_PIXEL) marked++
      }
      return post.call(this, message, ...rest)
    }
    for (const showPeriodLabels of [true, false]) {
      marked = 0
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
      if (marked >= w * h) throw new Error(iterationFunction + ': entire frame sent to CPU')
      counts.push(marked)
    }
  } finally {
    Worker.prototype.postMessage = post
  }
  return { iterationFunction, julia, pixels: w * h, cpuPixelsWithLabels: counts[0], cpuPixelsWithoutLabels: counts[1] }
}

// テストと同じ座標を実際の UI で開く。表示用の丸めた数値を経由しない。
const links = document.createElement('p')
links.append('Open in the app: ')
for (const name of views) {
  const { fixedCenter, fixedZoom, fixedScale, expression } = renderCases[name]
  const fixed = bigInt => ({ bigInt, scale: fixedScale })
  const index = functionPresets.findIndex(entry => entry.expr === expression)
  const params = encodeSettings({
    center: fixedCenter.map(fixed), zoom: fixed(fixedZoom), max_iter: common.maxIter, smooth: common.smooth,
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
  }
  for (const expr of ['sin(z) + c', 'cos(z) + c', 'tan(z)^2 + c', 'exp((z^2*Im(z))) + c']) {
    await check(report.period, () => checkPeriod(device, expr))
  }
  await check(report.period, () => checkPeriod(device, 'sin(z) + c', true))
  result.textContent = 'PASS\n' + JSON.stringify(report, null, 2)
} catch (error) {
  result.textContent = 'FAIL: ' + error.stack + '\n' + JSON.stringify(report, null, 2)
  throw error
} finally {
  device.queue.submit = submit
  device.destroy()
}
