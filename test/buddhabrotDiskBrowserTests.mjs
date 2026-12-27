import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { BuddhabrotRunner } from '../buddhabrot.mjs'
import { getBuddhaPalette } from '../buddhaPalettes.mjs'
import { fromNumber } from '../fxp.mjs'
const result = document.querySelector('#result')
const assert = (ok, message) => { if (!ok) throw new Error(message) }
try {
  const adapter = await navigator.gpu?.requestAdapter()
  assert(adapter, 'WebGPU unavailable')
  const device = await adapter.requestDevice()
  const rows = []
  try {
    for (const [fractalType, maxIter, samples] of [['custom', 1, 20000], ['custom', 64, 40000], ['julia-custom', 64, 40000]]) {
      const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
      try {
        const params = { width: 512, height: 512, center: { x: 0, y: 0 }, zoom: 0.5,
          samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
          samples, maxIter, sampleSeed: 12345, gpu: true, reusePipelines: true,
          fractalType, iterationFunction: fractalType === 'custom' ? 'c+0' : 'z+0',
          escapeRadius: 10, mode: 'antibuddha', buddhaBandMode: 'perPoint',
          palette: { bands: [{ color: [255, 255, 255], ratio: 1 }] } }
        let error
        runner.onComplete = data => { error = data.error }
        runner.onProgress = () => {}
        const run = async (options) => {
          device.pushErrorScope('validation')
          await runner.start(options)
          const validation = await device.popErrorScope()
          assert(!error && !validation && !runner._cpuRunner, error || validation?.message || 'CPU fallback')
          return runner.densityR.slice()
        }
        const disk = await run(params)
        let mass = 0, radiusMass = 0, outerMass = 0
        for (let i = 0; i < disk.length; i++) {
          if (!disk[i]) continue
          const x = ((i % 512) + 0.5) / 64 - 4
          const y = (Math.floor(i / 512) + 0.5) / 64 - 4
          const r2 = x * x + y * y
          assert(r2 < 16.1, 'Disk sampled a corner outside radius 4')
          mass += disk[i]; radiusMass += r2 * disk[i]
          if (r2 > 14) outerMass += disk[i]
        }
        assert(mass > 0 && Math.abs(radiusMass / mass - 8) < 0.2, 'Disk must be uniform in area')
        assert(outerMass / mass > 0.09, 'Disk must reach radius 4')
        const rectangle = await run({ ...params, samplingRadius: undefined })
        assert(rectangle.some((value, i) => value > 0 && Math.abs((i % 512) - 256) > 220 && Math.abs(Math.floor(i / 512) - 256) > 220),
          'Current View rectangle must still sample its corners')
        const replay = await run(params)
        assert(replay.every((value, i) => value === disk[i]), 'Switching rectangle/disk reused stale GPU pipelines')
        rows.push({ fractalType, maxIter, samples, meanRadiusSquared: radiusMass / mass })
      } finally { runner.dispose() }
    }
    // 報告されたズーム境界の両側で、左側の軌道が保持されること。
    for (const [zoom, x, y] of [
      [0.9566303671497955, -0.9479452767151968, 0.10852589244875467],
      [1.0231724767554273, -0.8962778127181061, 0.10223741821226666],
    ]) {
      const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
      try {
        let error
        runner.onComplete = data => { error = data.error }
        runner.onProgress = () => {}
        await runner.start({ width: 800, height: 600, samples: 3000000, maxIter: 1000,
          center: { x, y }, zoom, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
          sampleSeed: 12345, gpu: true, fractalType: 'custom', iterationFunction: 'conj(z)^z + c',
          z0Real: 0, z0Imag: 0, escapeRadius: 4, mode: 'antibuddha', buddhaBandMode: 'perPoint',
          palette: getBuddhaPalette('Preset-05'), brightness: 6, gamma: 0.1 })
        assert(!error && !runner._cpuRunner, error || 'CPU fallback')
        let leftPixels = 0
        for (let i = 0; i < 800 * 600; i++) {
          if (i % 800 < 700 && runner.densityR[i] + runner.densityG[i] + runner.densityB[i] > 0) leftPixels++
        }
        assert(leftPixels > 10000, `Orbits disappeared at zoom ${zoom}`)
        rows.push({ zoom, leftPixels })
      } finally { runner.dispose() }
    }
    // 単精度で足りる倍率と足りない倍率の境目を越えても、GPU だけで描き、同じ標本の軌道が残ること。
    const palette = getBuddhaPalette('Preset-05')
    const draw = async (Runner, options, zoom) => {
      let error, fallback = false
      // CPU へ切り替わった痕跡は完了時に片付くので、描画中に調べる。
      const runner = new Runner({ workerCount: 4, ...options, devicePromise: Promise.resolve(device),
        onProgress: () => { fallback ||= !!runner._cpuRunner } })
      try {
        await runner._workersReady
        const complete = new Promise(resolve => {
          runner.onComplete = data => { error = data?.error; resolve() }
        })
        runner.start({ ...options, zoom })
        await complete
        assert(!error && !fallback, error || `CPU fallback at zoom ${zoom}`)
        return Float64Array.from(runner.densityR, (r, i) => r + runner.densityG[i] + runner.densityB[i])
      } finally { runner.dispose?.() ?? runner.terminate?.() }
    }
    const fixed = (value) => fromNumber(value, 100).toJSON()
    const deepView = ({ x, y }, zoom) => ({ center: [fixed(x), fixed(y)], zoom: fixed(zoom) })
    const share = (a, b) => {
      let common = 0, total = 0
      for (let i = 0; i < a.length; i++) { common += Math.min(a[i], b[i]); total += Math.max(a[i], b[i]) }
      return total ? common / total : 0
    }
    const ship = { width: 960, height: 550, samples: 3000000, maxIter: 1000, gpu: true, renderDelay: 0, fractalType: 'custom',
      iterationFunction: '(|Re(z)| - i*|Im(z)|)^2 + c', center: { x: -0.004569822626492006, y: -0.4978656941240338 },
      z0Real: 0, z0Imag: 0, escapeRadius: 4, mode: 'antibuddha', buddhaBandMode: 'perPoint', palette, sampleSeed: 912315291 }
    // 円盤から始まる軌道は、単独の点に限り丸めで行き先が変わる。弧を作る軌道が消えれば 0.7 を大きく下回る。
    const deep = { ...ship, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4 }
    const shallow = { ...deep, center: { x: -0.004571017650993782, y: -0.49786598790611497 } }
    const points = (density) => [...density.keys()].filter(i => density[i] > 0)
      .map(i => [i % ship.width + 0.5 - ship.width / 2, Math.floor(i / ship.width) + 0.5 - ship.height / 2])
    const inner = points(await draw(BuddhabrotWebGPU, { ...deep, fixedView: deepView(deep.center, 9131.28) }, 9131.28))
    const scale = 9131.28 / 6381.8
    const shift = ['x', 'y'].map(axis => (shallow.center[axis] - deep.center[axis]) * 9131.28 * ship.width / 4)
    const moved = points(await draw(BuddhabrotWebGPU, shallow, 6381.8)).map(([x, y]) => [x * scale + shift[0], y * scale + shift[1]])
      .filter(([x, y]) => Math.abs(x) < ship.width / 2 - 3 && Math.abs(y) < ship.height / 2 - 3)
    const kept = moved.filter(([x, y]) => inner.some(([u, v]) => Math.hypot(x - u, y - v) < 3)).length
    rows.push({ name: 'Zoom from 6381.8 to 9131.28', points: moved.length, kept })
    assert(moved.length > 10 && kept === moved.length, `Only ${kept} of ${moved.length} points remained after zooming in`)
    for (const [name, options, zoom, least] of [
      ['Anti, disk', deep, 9131.28, 0.7],
      ['Current View', { ...ship, iterationFunction: 'z^2 + c', mode: 'buddha', samples: 100000, center: { x: -0.7436438, y: 0.1318259 } }, 1e7, 0.98],
    ]) {
      const params = { ...options, fixedView: deepView(options.center, zoom) }
      const gpu = await draw(BuddhabrotWebGPU, params, zoom)
      const workers = await draw(BuddhabrotRunner, { ...params, gpu: false }, zoom)
      const visits = gpu.reduce((sum, value) => sum + value, 0)
      const agreement = share(gpu, workers)
      rows.push({ name, zoom, visits, agreement })
      assert(visits > 1, `${name}: no orbit to compare at zoom ${zoom}`)
      assert(agreement >= least, `${name}: GPU and fixed-point orbits differ at zoom ${zoom} (${agreement})`)
    }
  } finally { device.destroy() }
  result.textContent = JSON.stringify({ status: 'PASS', rows }, null, 2)
} catch (error) { result.textContent = `FAIL: ${error.stack}`; console.error(error) }
