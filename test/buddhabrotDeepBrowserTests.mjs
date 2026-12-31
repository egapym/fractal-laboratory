// 単精度 2 個の組でも画素を区別できない画角を GPU だけで描き、固定小数点の Worker と同じ軌道になることを調べる。
import { BuddhabrotRunner } from '../buddhabrot.mjs'
import { getBuddhaPalette } from '../buddhaPalettes.mjs'
import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { fixedFormula } from '../customFixedFormula.mjs'
import { FxP, fromJSON, fromNumber } from '../fxp.mjs'

const result = document.querySelector('#result')
const assert = (ok, message) => { if (!ok) throw new Error(message) }
const WIDTH = 240, HEIGHT = 180
// c=i の近くにある小さな Mandelbrot 集合の核。内側の標本の軌道は、周期ごとに画面へ戻る。
const NUCLEI = [
  { period: 39, depth: 28.6, x: '-0.000000000000006372794313245092838325', y: '1.000000000000003179948156937617312508' },
  { period: 121, depth: 90.3, x: '-0.0000000000000000000000000000000000000000000003148389386370923066889292120480739453391545623486991882', y: '1.0000000000000000000000000000000000000000000009419731340463869563236319362046612034659243345781261122' },
  { period: 374, depth: 281.1, x: '-0.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000055111253309350863372430771059608916814942831722297331085793921687077964463059729887737164597286824100347583078298036457966624809592299065154517742269855', y: '1.0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000066830706606372082390652528053586714600595215658021683789058978909398240478136032042498265838233133795679548016213828500146213791729864591294950357730409' }
]
const zoomAt = (depth, bits) => new FxP(BigInt(Math.round(10 ** (depth % 1) * 1e6)) * 10n ** BigInt(Math.floor(depth)) * (1n << BigInt(bits)) / 1000000n, bits)
const bitsFor = (depth) => Math.ceil(depth * 3.33) + 120
const decimal = (text, bits) => {
  const [whole, digits = ''] = text.replace('-', '').split('.')
  const value = (BigInt(whole + digits) << BigInt(bits)) / 10n ** BigInt(digits.length)
  return new FxP(text.startsWith('-') ? -value : value, bits)
}
const screen = ([x, y], depth, bits) => ({ center: [x, y].map((v) => v.toJSON()), zoom: zoomAt(depth, bits).toJSON() })

try {
  const adapter = await navigator.gpu?.requestAdapter()
  assert(adapter, 'WebGPU unavailable')
  const device = await adapter.requestDevice()
  const rows = []
  const draw = async (Runner, options) => {
    let error, fallback = false
    // CPU へ切り替わった痕跡は完了時に片付くので、描画中に調べる。
    const runner = new Runner({ workerCount: 4, ...options, devicePromise: Promise.resolve(device),
      onProgress: () => { fallback ||= !!runner._cpuRunner } })
    try {
      await runner._workersReady
      const complete = new Promise((resolve) => { runner.onComplete = (data) => { error = data?.error; resolve() } })
      runner.start(options)
      await complete
      assert(!error, error)
      return { fallback, density: Float64Array.from(runner.densityR, (r, i) => r + runner.densityG[i] + runner.densityB[i]) }
    } finally { runner.dispose?.() ?? runner.terminate?.() }
  }
  const compare = async (name, options, { least = 0.98, gpu = true } = {}) => {
    const plain = ({ center, zoom }) => ({ center: { x: fromJSON(center[0]).toNumber(), y: fromJSON(center[1]).toNumber() }, zoom: fromJSON(zoom).toNumber() })
    const { fixedView, fixedSampling } = options, source = fixedSampling && plain(fixedSampling)
    const params = { width: WIDTH, height: HEIGHT, samples: 4000, maxIter: 500, gpu: true, renderDelay: 0, fractalType: 'custom',
      z0Components: 'both', z0Real: 0, z0Imag: 0, escapeRadius: 4, mode: 'antibuddha', buddhaBandMode: 'perPoint',
      palette: getBuddhaPalette('Preset-05'), sampleSeed: 912315291, ...plain(fixedView),
      ...(source && { samplingCenter: source.center, samplingZoom: source.zoom, samplingAspect: HEIGHT / WIDTH }), ...options }
    const started = performance.now(), drawn = await draw(BuddhabrotWebGPU, params)
    const turned = performance.now(), workers = await draw(BuddhabrotRunner, { ...params, gpu: false })
    let common = 0, total = 0, visits = 0
    for (let i = 0; i < drawn.density.length; i++) {
      common += Math.min(drawn.density[i], workers.density[i])
      total += Math.max(drawn.density[i], workers.density[i])
      visits += workers.density[i]
    }
    rows.push({ name, visits, agreement: common / total, fallback: drawn.fallback,
      gpuMs: Math.round(turned - started), workerMs: Math.round(performance.now() - turned) })
    assert(visits > 100, `${name}: no orbit to compare`)
    assert(drawn.fallback === !gpu, `${name}: ${gpu ? 'the CPU took over' : 'the GPU must leave this orbit to the Workers'}`)
    assert(common / total >= least, `${name}: GPU and fixed-point orbits differ (${common / total}) ${JSON.stringify(rows)}`)
  }
  try {
    for (const { period, depth, x, y } of NUCLEI) {
      const bits = bitsFor(depth), iterationFunction = 'z^2 + c'
      const fixedView = screen([decimal(x, bits), decimal(y, bits)], depth - 0.5, bits)
      await compare(`Anti, period ${period}, 1e${depth}`, { iterationFunction, fixedView, maxIter: 1000 })
      if (period < 100) await compare(`Buddha, period ${period}, 1e${depth}`, { iterationFunction, fixedView, maxIter: 1000, mode: 'buddha' })
      if (period < 100) await compare(`Buddha per trajectory, period ${period}, 1e${depth}`, { iterationFunction, fixedView, maxIter: 1000, mode: 'buddha', buddhaBandMode: 'perTrajectory' })
    }
    // 同じ点を回り始めた軌道は途中で打ち切り、残りの反復で通る点をまとめて加える。
    for (const buddhaBandMode of ['perTrajectory', 'perPoint']) {
      const depth = 24.86, bits = bitsFor(depth), center = ['-0.261841454255466621434922191010480930097698384', '-0.976905989884677970068490055376919559919500338']
      await compare(`Anti ${buddhaBandMode}, closed, 1e${depth}`, { iterationFunction: 'z^3 + c', fixedView: screen(center.map((v) => decimal(v, bits)), depth, bits), maxIter: 5000, samples: 1500, buddhaBandMode })
    }
    // 標本域と画面が別の場所にある描画。n 回目の点が集まる所を画面の中心にする。
    for (const [iterationFunction, steps, depth, extra] of [
      ['sin(z) + c', 4, 14], ['sin(z) + c', 4, 14, { closer: 1.3 }], ['zeta(z) + c', 3, 14, { samples: 150 }], ['zeta(z) + c', 2, 6, { samples: 150, start: [0.2, 3.4] }], ['z*z + c - 0.15*zAt(1)', 4, 14],
      ['z^2 + c + 0.05*zDelay(n/2)', 4, 14], ['z^2 + c + 0.05*zDelay(n/2)', 4, 6], ['z*z + z/c', 3, 14, { z0Real: -1, gpu: false }],
      // 参照が範囲の外へ出た後に周期へ落ち着く式。標本の軌道は、反復の上限まで参照に沿って進む。
      ['((1/z)/c)*(z+1/z)', 3, 10, { z0Real: 1, start: [0.31080498413533214, 0.3916634548137416], maxIter: 1000 }],
    ]) {
      const { gpu = true, closer = 0, start = [-0.52, 0.31], ...options } = extra ?? {}, bits = bitsFor(depth), { evaluate, math } = fixedFormula(iterationFunction, bits)
      const c = start.map(math.literal), history = []
      let z = [options.z0Real ?? 0, 0].map(math.literal)
      for (let n = 0; n < steps; n++) { history.push(z); z = evaluate({ z, c, n, history }) }
      const at = ([x, y]) => [new FxP(x, bits), new FxP(-y, bits)]
      await compare(`${iterationFunction}, 1e${depth + closer}`, { iterationFunction, maxIter: 100, samples: 1500, ...options,
        fixedView: screen(at(z), depth - 1 + closer, bits), fixedSampling: screen(at(c), depth, bits) }, { gpu })
    }
    // Julia の円盤標本。どの軌道も引き込まれる点の少し外側を画面の中心にする。
    for (const [iterationFunction, juliaRe, juliaIm] of [['z^3 + c', 0.3, 0.2], ['(|Re(z)| - i*|Im(z)|)^2 + c', -0.3, 0.2]]) {
      const depth = 14, bits = bitsFor(depth), { evaluate, math } = fixedFormula(iterationFunction, bits)
      const c = [juliaRe, juliaIm].map(math.literal)
      let z = [0, 0].map(math.literal)
      for (let n = 0; n < 1500; n++) z = evaluate({ z, c, n, history: [] })
      const aside = (part) => fromNumber(1, bits).bigInt / (part * 10n ** BigInt(depth))
      await compare(`Julia ${iterationFunction}, 1e${depth}`, { iterationFunction, juliaRe, juliaIm, fractalType: 'julia-custom', samples: 1500,
        samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
        fixedView: screen([new FxP(z[0] + aside(300n), bits), new FxP(-z[1] - aside(330n), bits)], depth, bits) })
    }
  } finally { device.destroy() }
  result.textContent = JSON.stringify({ status: 'PASS', rows }, null, 2)
} catch (error) { result.textContent = `FAIL: ${error.stack}`; console.error(error) }
