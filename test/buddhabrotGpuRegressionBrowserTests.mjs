import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { getBuddhaPalette } from '../buddhaPalettes.mjs'

const assert = (condition, message) => {
  if (!condition) throw new Error(message)
}
const section = new URLSearchParams(location.search).get('case') ?? 'regressions'
const includes = name => section === 'all' || section === name

async function run() {
  assert(['all', 'regressions', 'offset-stress'].includes(section), 'Unknown test group: ' + section)
  const adapter = await navigator.gpu?.requestAdapter()
  assert(adapter, 'WebGPU unavailable')
  const device = await adapter.requestDevice()
  let densityMaps = 0
  let sampleBase = 0
  const queue = new Proxy(device.queue, {
    get(target, key) {
      if (key === 'writeBuffer')
        return (buffer, offset, data, dataOffset = 0, size) => {
          if (sampleBase && offset === 96 && data instanceof Uint32Array && data.length === 3) {
            const start = sampleBase + data[1] + data[2] * 0x100000000
            return target.writeBuffer(buffer, offset, new Uint32Array([data[0], start, Math.floor(start / 0x100000000)]))
          }
          return target.writeBuffer(buffer, offset, data, dataOffset, size)
        }
      const value = Reflect.get(target, key, target)
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  const probe = new Proxy(device, {
    get(target, key) {
      if (key === 'queue') return queue
      if (key === 'createBuffer') return descriptor => {
        const buffer = target.createBuffer(descriptor)
        if (descriptor.usage & GPUBufferUsage.MAP_READ) {
          const map = buffer.mapAsync.bind(buffer)
          buffer.mapAsync = (...args) => { densityMaps++; return map(...args) }
        }
        return buffer
      }
      const value = Reflect.get(target, key, target)
      return typeof value === 'function' ? value.bind(target) : value
    },
  })
  device.pushErrorScope('validation')
  try {
    // 有限描画は、軌道の処理を何度に分けても、画像全体の読み戻しを繰り返さない。
    if (includes('regressions')) {
      for (const options of [{ mode: 'buddha' }, { mode: 'antibuddha', fractalType: 'custom', iterationFunction: 'z*z+c+0.1*zDelay(2)' }]) {
        const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
        let failure
        runner.onComplete = result => { if (result.error) failure = result.error }
        densityMaps = 0
        await runner.start({ gpu: true, width: 640, height: 640, samples: 250000, maxIter: 1000, sampleSeed: 0x1badb002,
          center: { x: 0, y: 0 }, zoom: 1, escapeRadius: 4, ...options })
        assert(!failure && !runner._cpuRunner, failure || 'Finite render fell back to CPU')
        assert(densityMaps >= 1 && densityMaps <= 2, `Unexpected full-image readbacks: ${densityMaps}`)
      }
    }
    // 実時間を待たずに定期的な読み戻しの境界を作る。各バッチのシードをそろえ、クリアと累積の後も全チャンネルが保たれることを確認する。
    if (includes('regressions')) {
      const clockDescriptor = Object.getOwnPropertyDescriptor(performance, 'now')
      let elapsedDisplayTime = 0
      Object.defineProperty(performance, 'now', { configurable: true, value: () => elapsedDisplayTime })
      try {
        for (const mode of ['buddha', 'antibuddha']) {
          const targetSamples = 4096 * 64
          for (const previews of [false, true]) {
            const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
            let count = 0, frames = 0, failure
            runner.onProgress = data => {
              count += data.delta
              if (previews) elapsedDisplayTime += 1001
              if (count >= targetSamples) runner.stop()
            }
            runner.onChunk = () => frames++
            runner.onComplete = result => { if (result.error) failure = result.error }
            await runner.start({ width: 64, height: 64, samples: targetSamples, maxIter: 1000,
              center: { x: 0, y: 0 }, zoom: 1, escapeRadius: 4, gpu: true, mode, continuous: true, sampleSeed: 0x1badb002 })
            assert(!failure && !runner._cpuRunner, failure || 'Continuous test fell back to CPU')
            // 停止した時点で投入済みの標本も描いて数える。報告した件数を有限描画し、密度と件数の対応を確かめる。
            assert(count >= targetSamples && count <= targetSamples + 64 * 64 * 16, 'Continuous Stop counted the wrong sample total')
            if (previews) assert(frames >= 2, 'Periodic GPU readback did not publish updates')
            const channels = [runner.densityR, runner.densityG, runner.densityB]
            const finite = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
            await finite.start({ width: 64, height: 64, samples: count, maxIter: 1000,
              center: { x: 0, y: 0 }, zoom: 1, escapeRadius: 4, gpu: true, mode, sampleSeed: 0x1badb002 })
            assert(!finite._cpuRunner, 'Finite reference fell back to CPU')
            const expected = [finite.densityR, finite.densityG, finite.densityB]
            // 桁あふれ防止の反映と定期表示では Float32 の加算順が異なり得るが、寄与はすべて保つ。
            for (let ch = 0; ch < channels.length; ch++) {
              const mismatch = channels[ch].findIndex((value, i) =>
                Math.abs(value - expected[ch][i]) > Math.max(1 / 1024, Math.abs(expected[ch][i]) * 0.000002))
              assert(mismatch === -1, `${mode}: continuous histogram clearing lost or duplicated density (${ch}/${mismatch}: ${expected[ch][mismatch]} vs ${channels[ch][mismatch]})`)
            }
          }
        }
      } finally {
        if (clockDescriptor) Object.defineProperty(performance, 'now', clockDescriptor)
        else delete performance.now
      }
    }
    // 報告座標で、桁上がりをまたぐバッチと200億以降の描画を検証する。
    if (includes('offset-stress')) {
      const width = 800, height = 600
      const limit = width * height * 256
      const plotted = new Uint8Array(width * height)
      const late = 20_000_000_000
      for (const base of [0x100000000 - width * height / 2, late >>> 0, late]) {
        sampleBase = base
        let continuousCoverage, samples = limit
        // 連続描画は投入済みの標本まで描いて止まるので、その件数を有限描画して比べる。
        for (const continuous of [true, false]) {
          let count = 0, failure
          const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
          runner.onProgress = ({ delta }) => {
            count += delta
            if (continuous && count >= limit) runner.stop()
          }
          runner.onComplete = (result) => { if (result.error) failure = result.error }
          await runner.start({ gpu: true, continuous, samples, width, height, maxIter: 1000, sampleSeed: 0x1badb002,
            center: { x: -1769255561243174 / 2 ** 64, y: -244430321922128 / 2 ** 64 },
            zoom: 28405270818401369120098 / 2 ** 64,
            iterationFunction: 'z*z + c', escapeRadius: 4, mode: 'buddha',
            samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4,
            palette: getBuddhaPalette('Preset-01'), buddhaBandMode: 'perTrajectory' })
          assert(!failure && !runner._cpuRunner, failure || 'High sample offset test fell back to CPU')
          assert(continuous ? count >= limit : count === samples, 'High sample offset changed the progress count')
          const coverage = runner.densityR.map((r, i) => Number(!!(r || runner.densityG[i] || runner.densityB[i])))
          if (continuous) {
            continuousCoverage = coverage
            samples = count
            continue
          }
          assert(coverage.every((value, i) => value === continuousCoverage[i]), 'Finite and Continuous sampled different pixels')
          let newPixels = 0
          for (let i = 0; i < coverage.length; i++) {
            if (!coverage[i]) continue
            if (!plotted[i]) newPixels++
            plotted[i] = 1
          }
          assert(newPixels > 0, `No new pixels at sample offset ${base}`)
        }
      }
      sampleBase = 0
    }
    // 固定した長い軌道は画面外で200ステップ以上進んでから拡大表示域に入る場合がある。収束判定用の格子は拡大前の座標に固定する。
    if (includes('regressions')) {
      for (const zoom of [100, 1000]) {
        let unlockedChannels
        for (const locked of [false, true]) {
          const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
          let failure
          runner.onComplete = result => { if (result.error) failure = result.error }
          const params = { gpu: true, width: 160, height: 90, samples: 16,
            maxIter: 600, mode: 'antibuddha', iterationFunction: 'z+0.005', fractalType: 'custom',
            z0Real: 0, escapeRadius: 4, center: { x: 1.5, y: 0 }, zoom,
            sampleSeed: 12345, samplingCenter: { x: 0, y: 0 }, samplingZoom: 1 }
          if (locked) params.convergenceView = { center: params.center, zoom, width: 160, height: 90 }
          await runner.start(params)
          assert(!failure && !runner._cpuRunner, failure || 'Deep zoom test fell back to CPU')
          const channels = [runner.densityR, runner.densityG, runner.densityB]
          assert(channels.some(channel => channel.some(value => value > 0)),
            `Orbit disappeared at zoom ${zoom} before entering the viewport`)
          if (!locked) unlockedChannels = channels.map(channel => channel.slice())
          else assert(channels.every((channel, ch) => channel.every((value, i) => value === unlockedChannels[ch][i])),
            'Enabling Fixed Samples added or removed orbit contributions')
        }
      }
      // Preset-05 は固定表示域外の後半の黄・赤の色帯を保持すること。
      let widePaletteChannels
      for (const locked of [false, true]) {
        const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(probe) })
        let failure
        runner.onComplete = result => { if (result.error) failure = result.error }
        await runner.start({ gpu: true, width: 160, height: 90, samples: 16, maxIter: 600,
          mode: 'antibuddha', iterationFunction: 'z+0.005', fractalType: 'custom',
          z0Real: 0, escapeRadius: 4, center: { x: 1.5, y: 0 }, zoom: 1,
          sampleSeed: 12345, samplingCenter: { x: 0, y: 0 }, samplingZoom: 1,
          palette: getBuddhaPalette('Preset-05'), buddhaBandMode: 'perPoint',
          convergenceView: locked ? { center: { x: 1.5, y: 0 }, zoom: 1000, width: 160, height: 90 } : undefined })
        assert(!failure && !runner._cpuRunner, failure || 'Zoom-out palette test fell back to CPU')
        const channels = [runner.densityR, runner.densityG, runner.densityB]
        if (!locked) widePaletteChannels = channels.map(channel => channel.slice())
        else {
          assert(channels[0].some(value => value > 0), 'Preset-05 lost yellow/red outside the lock')
          assert(channels.every((channel, ch) => channel.every((value, i) => value === widePaletteChannels[ch][i])),
            'Zooming out of the fixed grid changed orbit hits or palette contributions')
        }
      }
    }
    const error = await device.popErrorScope()
    assert(!error, error?.message)
    const passed = []
    if (includes('regressions')) passed.push('bounded finite readback; continuous readback/Stop density parity; locked deep-zoom orbit retention; Preset-05 zoom-out palette parity')
    if (includes('offset-stress')) passed.push('finite and continuous plot new pixels beyond 20 billion samples')
    return `PASS: ${passed.join('; ')}`
  } finally {
    device.destroy()
  }
}

try {
  document.querySelector('#result').textContent = await run()
} catch (error) {
  document.querySelector('#result').textContent = 'FAIL: ' + (error.stack || error)
  console.error(error)
}
