// Node では CPU、HTML では実際の Worker と WebGPU を検証する。
import { getBuddhaPalette } from '../buddhaPalettes.mjs'

const assert = (ok, message) => { if (!ok) throw new Error(message) }
const browser = typeof document !== 'undefined'
const palette = getBuddhaPalette('Preset-05')
const cases = [
  { name: 'stationary', expression: '0', next: () => 0, maxIter: 10000 },
  { name: 'two-point cycle', expression: '-z+0.00390625', next: z => -z + 1 / 256 },
  { name: 'subpixel drift', expression: 'z+0.0000152587890625', next: z => z + 1 / 65536 },
  { name: 'motion after 300 stationary steps', expression: 'z+0.00390625*(n/300-fract(n/300))',
    next: (z, n) => z + Math.floor(n / 300) / 256, maxIter: 600 },
  { name: 'escape after subpixel drift', expression: 'z+0.0000152587890625',
    next: z => z + 1 / 65536, escapeRadius: 1 / 256, mode: 'buddha' },
]

async function cpuDensity(params) {
  const channels = Array.from({ length: 3 }, () => new Float64Array(params.width * params.height))
  let worker
  if (browser) {
    worker = new Worker(new URL('../buddhabrotWorker.mjs', import.meta.url), { type: 'module' })
  } else {
    const [{ readFileSync }, vm, parser, projection, config, sampling] = await Promise.all([
      import('node:fs'), import('node:vm'), import('../customFunctionParser.mjs'),
      import('../buddhabrotProjection.mjs'), import('../buddhabrotRenderConfig.mjs'), import('../buddhabrotSampling.mjs'),
    ])
    const source = readFileSync(new URL('../buddhabrotWorker.mjs', import.meta.url), 'utf8')
      .replace(/^import .*$/gm, '')
    worker = { terminate() {}, postMessage(data) { context.self.onmessage({ data }) } }
    const context = vm.createContext({ self: {}, console, setTimeout: callback => queueMicrotask(callback),
      ...parser, ...projection, ...config, ...sampling,
      postMessage: data => worker.onmessage({ data }),
    })
    vm.runInContext(source, context)
  }
  try {
    await new Promise((resolve, reject) => {
      worker.onerror = reject
      worker.onmessage = ({ data }) => {
        if (data.type === 'error') reject(new Error(data.message))
        if (data.type === 'done') resolve()
        if (data.type !== 'chunk') return
        const chunk = data.chunk
        for (const [ch, key] of ['r', 'g', 'b'].entries()) {
          for (let i = 0; i < chunk.indices.length; i++) channels[ch][chunk.indices[i]] += chunk[key][i]
        }
      }
      worker.postMessage({ ...params, cmd: 'start', jobId: 1, paletteStops: palette })
    })
    return channels
  } finally { worker.terminate() }
}

// 実数の漸化式と Preset-05 の均等な4区間から全軌道の期待値を求める。描画側の収束判定とは独立させる。
function oracle(test, params) {
  const points = []
  let z = 0, escaped = false
  for (let n = 0; n < params.maxIter; n++) {
    z = test.next(z, n)
    if (Math.abs(z) > params.escapeRadius) { escaped = true; break }
    points.push(z)
  }
  const channels = Array.from({ length: 3 }, () => new Float64Array(params.width * params.height))
  const hits = new Uint32Array(params.width * params.height)
  if (escaped !== (params.mode === 'buddha')) return { channels, hits }
  for (const [k, x] of points.entries()) {
    const px = Math.floor((x - params.center.x) * params.zoom * params.width / 4 + params.width / 2)
    if (px < 0 || px >= params.width) continue
    const idx = params.height / 2 * params.width + px
    hits[idx] += params.samples
    const frac = params.buddhaBandMode === 'perTrajectory' ? points.length / params.maxIter : k / params.maxIter
    const band = Math.min(3, Math.floor(frac * 4))
    const a = palette.bands[band].color, b = palette.bands[Math.min(3, band + 1)].color
    const t = Math.min(1, Math.max(0, frac * 4 - band))
    for (let ch = 0; ch < 3; ch++) channels[ch][idx] += (a[ch] + (b[ch] - a[ch]) * t) / 255 * 1.2 * params.samples
  }
  return { channels, hits }
}

async function run() {
  let device, gpuRunner, checks = 0
  if (browser) {
    const adapter = await navigator.gpu?.requestAdapter()
    assert(adapter, 'WebGPU unavailable')
    device = await adapter.requestDevice()
    const { BuddhabrotWebGPU } = await import('../buddhabrotWebGPU.mjs')
    gpuRunner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
  }
  try {
    for (const test of cases) for (const buddhaBandMode of ['perPoint', 'perTrajectory']) {
      // 広い表示域と軌道後半のずれを拡大した表示域でシードと取得範囲をそろえる。
      for (const zoom of [1, 1024]) for (const renderDelay of browser ? [0] : [0, 1]) {
        const params = { width: 160, height: 90, samples: 1,
          maxIter: test.maxIter || 1024,
          center: { x: 3 / 256, y: 0 }, zoom, sampleSeed: 12345,
          samplingCenter: { x: 0, y: 0 }, samplingZoom: 1, samplingAspect: 90 / 160,
          escapeRadius: test.escapeRadius || 4, mode: test.mode || 'antibuddha',
          z0Real: 0, z0Imag: 0, fractalType: 'custom', iterationFunction: test.expression,
          buddhaBandMode, renderDelay, palette,
          // 旧設定に保存された格子は粗さにかかわらず結果に影響してはならない。
          convergenceView: { center: { x: 0, y: 0 }, zoom: zoom === 1 ? 1000 : 1, width: 160, height: 90 },
        }
        const outputs = [['CPU', await cpuDensity(params)]]
        if (gpuRunner && renderDelay === 0) {
          // バッチ途中でクリアせず u32 のヒストグラム容量を超える。GPU の整数加算だけを検証するため、CPU は1軌道に制限する。
          const samples = test.name === 'stationary' ? 512 : 1
          let failure
          gpuRunner.onComplete = data => { failure = data.error }
          device.pushErrorScope('validation')
          await gpuRunner.start({ ...params, samples, gpu: true })
          const error = await device.popErrorScope()
          assert(!failure && !error && !gpuRunner._cpuRunner, failure || error?.message || 'GPU fallback')
          outputs.push(['GPU', [gpuRunner.densityR, gpuRunner.densityG, gpuRunner.densityB], samples])
        }
        for (const [backend, actual, samples = 1] of outputs) {
          const expected = oracle(test, { ...params, samples })
          for (let ch = 0; ch < 3; ch++) for (let i = 0; i < expected.hits.length; i++) {
            // GPU は各寄与を 1/1024 単位に量子化し、CPU は Float32 に蓄積する。
            const tolerance = 0.001 * expected.hits[i] + 0.0001
            assert(Math.abs(actual[ch][i] - expected.channels[ch][i]) < tolerance,
              `${backend}: ${test.name}, ${buddhaBandMode}, zoom=${zoom}, delay=${renderDelay}, channel=${ch}, pixel=${i}: ${actual[ch][i]} != ${expected.channels[ch][i]}`)
          }
          checks++
        }
      }
    }
    if (gpuRunner) {
      // 同じ軌道を 2 倍の回数だけ描き、色表の末尾を越えた点とパレット変更後の再利用を検証する。
      const { BuddhabrotWebGPU } = await import('../buddhabrotWebGPU.mjs')
      const cached = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
      try {
        for (const [id, maxIter, buddhaBandMode] of [
          ['Preset-05', 1025, 'perPoint'], ['Preset-03', 2051, 'perPoint'], ['Preset-03', 1031, 'perTrajectory'],
        ]) {
          const params = { width: 128, height: 64, center: { x: 0, y: 0 }, zoom: 1, sampleSeed: 12345,
            gpu: true, mode: 'antibuddha', iterationFunction: '0.25-z', fractalType: 'custom',
            palette: getBuddhaPalette(id), maxIter, buddhaBandMode }
          device.pushErrorScope('validation')
          await gpuRunner.start({ ...params, samples: 16384 })
          await cached.start({ ...params, samples: 32768, reusePipelines: true })
          const validation = await device.popErrorScope()
          assert(!validation && !cached._cpuRunner && !gpuRunner._cpuRunner, validation?.message || 'GPU fallback')
          assert(gpuRunner.densityR.some(v => v !== 0), 'Direct palette produced no hits')
          for (const ch of ['densityR', 'densityG', 'densityB']) {
            assert(cached[ch].every((v, i) => v === 2 * gpuRunner[ch][i]), 'Palette table changed ' + ch)
          }
          checks++
        }
      } finally { cached.dispose() }
      // 桁上がり時の変換では一度だけ丸める。各ワードを別々に丸めると半単位を失う Float32 の中点も含める。
      const { createGpuDensityReadback } = await import('../buddhabrotGpuDensity.mjs')
      // 上位ワードは 2^31 単位。下位ワードが 2^31 以上のまま残り、合計で桁が上がる場合も含める。
      const lows = new Uint32Array([0, 1, 0xffffffff, 0x20000101, 0x200000ff, 0x80000000, 0, 0xffffffff, 0xffffffff])
      const highs = new Uint32Array([0, 0, 0, 2, 2, 6, 1 << 24, 0x80000000, 1])
      const inputs = [lows, highs].map(words => {
        const buffer = device.createBuffer({ size: lows.byteLength * 3,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })
        device.queue.writeBuffer(buffer, 0, Uint32Array.from({ length: words.length * 3 }, (_, i) => words[Math.floor(i / 3)]))
        return buffer
      })
      const converted = createGpuDensityReadback(device, inputs, lows.byteLength * 3, 1024)
      const read = device.createBuffer({ size: lows.byteLength * 3,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
      try {
        device.pushErrorScope('validation')
        const encoder = device.createCommandEncoder()
        converted.encode(encoder)
        encoder.copyBufferToBuffer(converted.output, 0, read, 0, lows.byteLength * 3)
        device.queue.submit([encoder.finish()])
        await read.mapAsync(GPUMapMode.READ)
        const values = new Float32Array(read.getMappedRange())
        for (let i = 0; i < values.length; i++) {
          const at = i % lows.length
          const wanted = Math.fround((lows[at] + highs[at] * 2147483648) / 1024)
          assert(values[i] === wanted, `Carry conversion ${at}: ${values[i]} != ${wanted}`)
        }
        read.unmap()
        const error = await device.popErrorScope()
        assert(!error, error?.message)
        checks++
      } finally { read.destroy(); converted.destroy(); for (const buffer of inputs) buffer.destroy() }
      // 元のバッチシードのまま投入単位を小さくする。c に依存する軌道を使い、末尾がワークグループ幅の倍数でない場合も含め、ヒストグラム境界での ID の欠落・重複・再抽選を検出する。
      const limits = new Proxy(device.limits, { get(target, key) {
        return key === 'maxComputeWorkgroupsPerDimension' ? 1 : Reflect.get(target, key, target)
      } })
      const limited = new Proxy(device, { get(target, key) {
        if (key === 'limits') return limits
        const value = Reflect.get(target, key, target)
        return typeof value === 'function' ? value.bind(target) : value
      } })
      const other = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(limited) })
      try {
        for (const size of [
          { width: 160, height: 90, samples: 513, maxIter: 10000 },
          // ヒストグラム読み戻しをまたいで高速・低速の圧縮キューを使い、同じシードの非圧縮経路と比較する。
          { width: 32, height: 32, samples: 65537, maxIter: 64 },
        ]) {
          let expected
          for (const runner of [gpuRunner, other]) {
            let failure
            runner.onComplete = data => { failure = data.error }
            device.pushErrorScope('validation')
            await runner.start({ gpu: true, ...size,
              center: { x: 0, y: 0 }, zoom: 1, sampleSeed: 12345, escapeRadius: 4,
              mode: 'antibuddha', iterationFunction: 'c', fractalType: 'custom',
              palette, buddhaBandMode: 'perPoint' })
            const error = await device.popErrorScope()
            assert(!failure && !error && !runner._cpuRunner, failure || error?.message || 'GPU fallback')
            const channels = [runner.densityR, runner.densityG, runner.densityB]
            if (!expected) expected = channels.map(channel => channel.slice())
            else assert(channels.every((channel, ch) => channel.every((v, i) => v === expected[ch][i])),
              'Dispatch subdivision changed seeded orbit coordinates or palette density')
            checks++
          }
        }
      } finally { other.stop() }
    }
    return `PASS: ${checks} full-orbit density checks; stationary/periodic/subpixel/late-motion/escaping orbits, Preset-05, zoom, both band modes; ${browser ? 'real CPU workers/WebGPU, overflow and seeded subdivision' : 'CPU immediate/delayed replay'}`
  } finally { gpuRunner?.stop(); device?.destroy() }
}

if (browser) {
  try { document.querySelector('#result').textContent = await run() }
  catch (error) { document.querySelector('#result').textContent = `FAIL: ${error.stack || error}` }
} else { console.log(await run()) }
