import { BuddhabrotRunner } from '../buddhabrot.mjs'
import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { getBuddhabrotAnalyticModel, getBuddhabrotCenteredAnalyticModel, getBuddhabrotPolynomialModel, getBuddhabrotShiftedAnalyticModel } from '../buddhabrotDeepAnalyticGpu.mjs'
import { createDeepTrajectory } from '../buddhabrotDeepZoom.mjs'
import { getBuddhabrotProjection } from '../buddhabrotProjection.mjs'
import { mixBuddhabrotSampleWord } from '../buddhabrotSampling.mjs'
import { getBuddhaPalette } from '../buddhaPalettes.mjs'
import { fromNumber } from '../fxp.mjs'
import { mapBuddhabrotFrame } from '../buddhabrotCpuColorMap.mjs'

const assert = (ok, message) => { if (!ok) throw new Error(message) }
const params = {
  gpu: true, width: 64, height: 64, samples: 2_000_000, maxIter: 1000,
  center: { x: -0.5, y: 0 }, zoom: 1, escapeRadius: 4,
  mode: 'buddha', fractalType: 'mandelbrot', sampleSeed: 12345,
  palette: getBuddhaPalette('Preset-01'), buddhaBandMode: 'perTrajectory',
}
const channels = runner => ['densityR', 'densityG', 'densityB'].map(key => runner[key])
const delay = ms => new Promise(resolve => setTimeout(resolve, ms))

// 完了済み GPU グループの進行を調整し、高速な機器でも少数サンプルで1秒間隔のプレビューを複数回検証する。サンプリングとシェーダーは共通。
function pacedDevice(device, fallback) {
  const queue = new Proxy(device.queue, { get(target, key) {
    if (key === 'onSubmittedWorkDone') return async () => {
      await target.onSubmittedWorkDone()
      await delay(50)
    }
    const value = Reflect.get(target, key, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
  const limits = new Proxy(device.limits, { get(target, key) {
    // Float32 への変換が1回の dispatch に収まらない条件で、同じ GPU の整数バッファ2本による読み戻しを選ぶ。
    return fallback && key === 'maxComputeWorkgroupsPerDimension'
      ? params.width * params.height / 256 - 1 : Reflect.get(target, key, target)
  } })
  return new Proxy(device, { get(target, key) {
    if (key === 'queue') return queue
    if (key === 'limits') return limits
    // 長い軌道を分ける経路は、件数の読み戻しで一群の完了を知る。
    if (key === 'createBuffer') return (descriptor) => {
      const buffer = target.createBuffer(descriptor)
      if (descriptor.label === 'Buddhabrot lane count readback') {
        const mapAsync = buffer.mapAsync.bind(buffer)
        buffer.mapAsync = async (...args) => {
          await mapAsync(...args)
          // 投入の上限を下げた条件では一群が小さく、回数が増える。
          await delay(fallback ? 3 : 100)
        }
      }
      return buffer
    }
    const value = Reflect.get(target, key, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
}

async function run() {
  const adapter = await navigator.gpu?.requestAdapter()
  assert(adapter, 'WebGPU unavailable')
  const device = await adapter.requestDevice()
  const reference = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
  const passed = []
  try {
    for (const fallback of [false, true]) {
      for (const stop of [false, true]) {
        const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(pacedDevice(device, fallback)) })
        let processed = 0, previews = 0, previousTime, previousSum = 0, failure
        const canvas = document.createElement('canvas')
        canvas.width = params.width
        canvas.height = params.height
        document.body.append(canvas)
        runner.onProgress = data => { processed += data.delta || 0 }
        runner.onComplete = data => { failure ||= data.error }
        runner.onChunk = chunk => {
          const now = performance.now()
          assert(runner.running && processed < params.samples, 'Preview arrived only after completion')
          assert(chunk.continuous === false, 'Finite preview marked Continuous')
          if (previousTime !== undefined) assert(now - previousTime >= 990, 'Preview exceeded one-second cadence')
          previousTime = now
          const sum = channels(runner).reduce((total, values) => total + values.reduce((s, v) => s + v, 0), 0)
          assert(sum > previousSum, 'Preview density did not grow')
          previousSum = sum
          const image = canvas.getContext('2d').createImageData(params.width, params.height)
          mapBuddhabrotFrame(...channels(runner), image.data, 1, 1.5)
          assert(image.data.some((v, i) => i % 4 !== 3 && v > 0), 'Empty preview image')
          canvas.getContext('2d').putImageData(image, 0, 0)
          previews++
          if (stop) runner.stop()
        }
        device.pushErrorScope('validation')
        await runner.start(params)
        const error = await device.popErrorScope()
        assert(!error && !failure && !runner._cpuRunner, error?.message || failure || 'CPU fallback')
        assert(previews >= (stop ? 1 : 2), 'Missing finite previews')
        assert(stop ? processed < params.samples : processed === params.samples, 'Incorrect completed sample count')
        assert(!!runner._cachedBuffers.densityReadback === !fallback, 'Wrong readback path')
        // アニメーションと同じ完了時のみの読み戻しを基準に、プレビューと停止でも同じサンプルの寄与がすべて残ることを確認する。
        let referencePreviews = 0
        reference.onChunk = () => referencePreviews++
        await reference.start({ ...params, samples: processed, reusePipelines: true })
        assert(referencePreviews === 0, 'Animation started publishing previews')
        assert(channels(runner).every((values, ch) => values.every((v, i) => v === channels(reference)[ch][i])),
          'Preview/Stop changed final seeded density')
        passed.push(`${fallback ? 'integer' : 'Float32'} readback, ${stop ? 'Stop' : 'completion'}: ${previews} previews, exact density`)
        runner.stop()
      }
    }
    return `PASS: ${passed.join('; ')}`
  } finally {
    reference.stop()
    device.destroy()
  }
}

async function checkAppDisplay() {
  const frame = document.createElement('iframe')
  frame.style.cssText = 'width:1000px;height:800px;border:0;display:block'
  frame.src = '../index.html'
  const loaded = new Promise(resolve => frame.addEventListener('load', resolve, { once: true }))
  document.body.append(frame)
  await loaded
  const doc = frame.contentDocument
  const waitFor = async (check, message) => {
    const deadline = performance.now() + 30000
    while (!check()) {
      assert(performance.now() < deadline, message)
      await delay(25)
    }
  }
  await waitFor(() => doc.getElementById('renderTimeValue').textContent.includes('ms'), 'Initial app render missing')
  const toggle = doc.getElementById('buddha-gpu')
  toggle.checked = true
  toggle.dispatchEvent(new frame.contentWindow.Event('change', { bubbles: true }))
  doc.getElementById('buddha-iterations').value = '5000000000'
  const view = doc.getElementById('buddha-toggle')
  const renderButton = doc.getElementById('buddha-render')
  const renderLabel = renderButton.textContent.trim()
  const canvas = doc.getElementById('mandelbrot-canvas')
  const context = canvas.getContext('2d')
  const draw = context.drawImage.bind(context)
  let draws = 0
  context.drawImage = (...args) => { draws++; return draw(...args) }
  try {
    for (const stop of [false, true]) {
      draws = 0
      renderButton.click()
      await waitFor(() => draws > 0, 'App did not display GPU preview')
      assert(view.disabled, 'App displayed GPU image only after completion')
      const previewDraws = draws
      assert(renderButton.textContent === 'Stop', 'Render button did not switch to Stop')
      if (stop) renderButton.click()
      await waitFor(() => view.checked && !view.disabled && draws > previewDraws && renderButton.textContent === renderLabel,
        'Completion/Stop did not publish final image and restore View')
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data
      assert(pixels.some((v, i) => i % 4 !== 3 && v > 0), 'Completion/Stop left app canvas blank')
    }
    const input = (id, value) => {
      const control = doc.getElementById(id)
      control.value = value
      control.dispatchEvent(new frame.contentWindow.Event('input', { bubbles: true }))
    }
    doc.getElementById('canvas-view-normal').click()
    await waitFor(() => !view.checked && doc.getElementById('buddha-view-announcement').textContent.includes('normal image.'),
      'Could not return to the ordinary image before stepped playback')
    input('buddha-iterations', '64')
    const batch = doc.getElementById('buddha-point-batch-size')
    const resetBatch = doc.getElementById('reset-buddha-point-batch-size')
    const resetSlowdown = doc.getElementById('reset-buddha-draw-speed')
    assert(batch.disabled && resetBatch.disabled, 'Batch controls are enabled at full speed')
    input('buddha-draw-speed', '25')
    assert(!batch.disabled && !resetBatch.disabled, 'Slowdown did not enable the batch controls')
    input('buddha-point-batch-size', '8')
    assert(toggle.checked, 'Changing playback controls switched GPU off')
    draws = 0
    renderButton.click()
    await waitFor(() => draws >= 3, 'Canvas did not show several GPU trajectory steps')
    assert(view.disabled && doc.getElementById('render-backend').textContent === 'WebGPU',
      'Stepped UI completed without playback or used CPU')
    assert(doc.getElementById('canvas-view-normal').checked &&
      doc.getElementById('canvas-view-buddhabrot').disabled &&
      doc.getElementById('buddha-view-announcement').textContent.includes('preview'),
    'A temporary preview was selected as the saved display')
    renderButton.click()
    await waitFor(() => view.checked && !view.disabled && doc.getElementById('canvas-view-buddhabrot').checked &&
      renderButton.textContent === renderLabel, 'Stop did not restore controls after stepped playback')
    resetSlowdown.click()
    resetBatch.click()
    assert(toggle.checked && doc.getElementById('buddha-draw-speed').value === '0' &&
      batch.disabled && resetBatch.disabled && batch.value === '8', 'Returning to full speed lost the stored batch size')
    input('buddha-draw-speed', '25')
    assert(!batch.disabled && !resetBatch.disabled && batch.value === '8', 'Slowdown did not restore the batch size')
    resetBatch.click()
    resetSlowdown.click()
    assert(toggle.checked && batch.disabled && batch.value === '64', 'Playback reset switched backend or missed defaults')
  } finally { context.drawImage = draw }
  return 'app canvas updates during finite GPU rendering and stepped playback; completion, Stop and Reset keep View/GPU settings'
}

// 小さい整数から、互いに離れた標本列のシードを作る。
const spreadSeed = (seed, stream = 0) => mixBuddhabrotSampleWord(seed + Math.imul(stream + 1, 0x9e3779b9))

// 通常の Worker から WebGPU に送られ、固定小数点の投影まで完了した標本だけを数える。
async function checkDeepWorker() {
  for (const [iterationFunction, mode, fractalType, power = 40, rejected = false] of [
    ['c', 'antibuddha', 'custom'], ['c+5*n', 'buddha', 'custom'], ['z', 'antibuddha', 'julia-custom'],
    ['c', 'antibuddha', 'custom', 350],
    ['2*z+c', 'buddha', 'custom', 45],
    ['0.5*z+0.125*zDelay(n/2)+c', 'antibuddha', 'custom', 45],
    ['0.5*z+0.125*zDelay(n/2)+c', 'buddha', 'custom', 45, true],
  ]) {
    const scale = Math.ceil(power * Math.log2(10)) + 64, unit = 1n << BigInt(scale)
    const value = n => ({ bigInt: String(n), scale })
    const fixedView = { center: [value(unit), value(0n)], zoom: value(unit * 10n ** BigInt(power)) }
    const options = { ...params, width: 16, height: 12, samples: 256, sampleSeed: spreadSeed(79), maxIter: rejected ? 128 : 3,
      zoom: 10 ** power, center: { x: 1, y: 0 }, fixedView, iterationFunction, mode, fractalType, workerCount: 1 }
    const runner = new BuddhabrotRunner(options)
    try {
      const render = async gpu => {
        const done = new Promise(resolve => { runner.onComplete = resolve })
        await runner.start({ ...options, gpu })
        await done
        return channels(runner).map(channel => channel.slice())
      }
      const expected = await render(false)
      const actual = await render(true)
      assert(runner.deepGpuSamples > 0, 'No deep samples completed on WebGPU')
      if (rejected) {
        assert(runner.deepGpuSamples === options.samples, 'Rejected samples fell back to CPU')
        assert(expected.every(channel => !channel.some(Boolean)), 'Expected no escaping orbits')
      } else assert(expected.some(channel => channel.filter(Boolean).length > 64), 'Collapsed deep sampling range ' + iterationFunction)
      assert(expected.every((channel, k) => channel.every((v, i) => v === actual[k][i])), 'Deep density mismatch')
    } finally { runner.terminate() }
  }
  return 'deep Worker GPU and CPU density parity'
}

// 直接 f32 では標本の座標が丸まる倍率でも、CPU の高精度経路と全バンドを照合する。
async function checkFixedQuadraticWorker() {
  const x = -0.743643887037151, y = -0.13182590420533, zoom = 32000
  const fixed = value => fromNumber(value, 80).toJSON()
  const fixedView = { center: [fixed(x), fixed(y)], zoom: fixed(zoom) }
  const options = { ...params, width: 377, height: 440, samples: 4096, sampleSeed: spreadSeed(3215), workerCount: 1,
    maxIter: 1000, center: { x, y }, zoom, fixedView, buddhaBandMode: 'perPoint' }
  const cases = [
    { name: 'Current View Mandelbrot', minGpu: 3072, visible: true },
    { name: 'Current View Tricorn', iterationFunction: 'conj(z)^2+c', fractalType: 'custom',
      buddhaBandMode: 'perTrajectory', minGpu: 3072, visible: true },
    { name: 'Initial View disk', samplingCenter: { x: 0, y: 0 }, samplingRadius: 4, samplingZoom: 0.5,
      minGpu: 3072 },
    { name: 'Anti-Buddhabrot', mode: 'antibuddha', minGpu: 3072 },
    { name: 'Partial Julia', fractalType: 'julia', juliaComponents: 'real', juliaRe: -0.713, juliaIm: 0.2,
      minGpu: 3072 },
  ]
  // 同じ内部の画角で、GPU から戻せる短軌道と、可視点の容量を超えて CPU で補う軌道を確認する。
  const interior = { center: { x: 0, y: 0 }, fixedView: { ...fixedView, center: [fixed(0), fixed(0)] },
    mode: 'antibuddha', width: 103, height: 83, samples: 256, visible: true }
  cases.push({ ...interior, name: 'Visible Anti-Buddhabrot', maxIter: 4, minGpu: 230 },
    { ...interior, name: 'CPU for more than 8 visits', maxIter: 32, maxGpu: 8 })
  const antiFar = { ...interior, center: { x: -0.5, y: 0 }, maxIter: 32, minGpu: 230 }
  const scale = 1230, unit = 1n << BigInt(scale)
  const deepValue = bigInt => ({ bigInt: String(bigInt), scale })
  cases.push(
    { ...antiFar, name: 'Exact first visit between GPU paths', zoom: 1e11,
      fixedView: { center: [fixed(-0.5), fixed(0)], zoom: fixed(1e11) } },
    { ...antiFar, name: 'Offscreen beyond Number range', zoom: Infinity,
      fixedView: { center: [deepValue(-unit / 2n), deepValue(0n)], zoom: deepValue(unit * 10n ** 350n) } },
  )
  for (const { name, minGpu = 0, maxGpu = Infinity, visible, ...configuration } of cases) {
    const scene = { ...options, ...configuration }, runner = new BuddhabrotRunner(scene)
    try {
      const render = async gpu => {
        const done = new Promise(resolve => { runner.onComplete = resolve })
        await runner.start({ ...scene, gpu })
        await done
        const rgba = new Uint8ClampedArray(scene.width * scene.height * 4)
        mapBuddhabrotFrame(...channels(runner), rgba, 1, 1.5)
        return [...channels(runner).map(channel => channel.slice()), rgba]
      }
      const expected = await render(false), actual = await render(true)
      assert(runner.deepGpuSamples >= minGpu && runner.deepGpuSamples <= maxGpu,
        'Unexpected certified GPU sample count (' + runner.deepGpuSamples + '): ' + name)
      if (visible) assert(expected[0].some(Boolean) || expected[1].some(Boolean) || expected[2].some(Boolean),
        'Missing visible reference density: ' + name)
      assert(expected.every((buffer, ch) => buffer.every((v, i) => v === actual[ch][i])),
        'Deep quadratic density or RGBA mismatch: ' + name)
    } finally { runner.terminate() }
  }
  return '9 deep GPU/CPU density and RGBA comparisons, including Initial View, Anti, partial Julia, bounded visits and extreme offscreen'
}

// 48bit では不確定が多い境界と、130bit でも誤差が増幅した既知の4標本を直接固定小数点と比較する。
async function checkQuadraticPrecisionTiers() {
  const a = await navigator.gpu.requestAdapter(), device = await a.requestDevice()
  const scale = 64, fixed = bigInt => ({ bigInt, scale })
  const fixedView = {
    center: [fixed('1999622954866232969'), fixed('-11757899915840301658')],
    zoom: fixed('36824378704135490510405163'),
  }
  const common = { ...params, width: 377, height: 440, fixedView,
    center: { x: Number(fixedView.center[0].bigInt) / 2 ** scale, y: -Number(fixedView.center[1].bigInt) / 2 ** scale },
    zoom: Number(fixedView.zoom.bigInt) / 2 ** scale }
  const draw = (seed, i) => {
    const key = mixBuddhabrotSampleWord(seed)
    const x = mixBuddhabrotSampleWord(i ^ key)
    return [x / 2 ** 32, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 2 ** 32]
  }
  const hard = [[2907570405, 161481], [1604670004, 39960], [1604670004, 231779], [4173303635, 32986]]
  const seeds = [spreadSeed(0x13579268), spreadSeed(0x9e3779b9, 1)]
  const ordinary = (n, seed = 0) => Array.from({ length: n }, (_, i) => draw(seeds[seed], i))
  const cases = [
    ['z^2+c', {}, [...hard.map(([seed, i]) => draw(seed, i)), [0, 0], ...ordinary(4091)]],
    ['conj(z)^2+c', { fractalType: 'custom' }, ordinary(512, 1)],
    ['(|Re(z)| - i*|Im(z)|)^2 + c', { fractalType: 'custom' }, ordinary(512, 1)],
    ['z^2+c', { fractalType: 'julia', juliaComponents: 'real', juliaRe: 0.108 }, ordinary(512, 1)],
    ['z^2+c', { fractalType: 'julia', juliaComponents: 'both', juliaRe: -0.7, juliaIm: 0.11 }, ordinary(512, 1)],
    ['z^2+c', { z0Real: 0.001, z0Imag: 0.002 }, ordinary(512, 1)],
  ]
  let compared = 0
  function pixel(coords, j) {
    const x = coords[j], y = coords[j + 1]
    return x >= 0 && y >= 0 ? y * common.width + x : -1
  }
  try {
    for (const [iterationFunction, overrides, samples] of cases) {
      const opts = { ...common, ...overrides, iterationFunction }
      const projection = getBuddhabrotProjection(iterationFunction, opts.fractalType)
      const cpu = createDeepTrajectory({ ...opts, directOnly: true }, projection)
      const batch = await createDeepTrajectory(opts, projection).prepareGpu(device, () => false)
      assert(batch, 'Missing quadratic precision tiers')
      const actual = new Int32Array(opts.maxIter * 2), expected = new Int32Array(actual.length)
      try {
        const read = await batch.compute(samples.length, i => samples[i])
        let withPixels = 0
        for (let i = 0; i < samples.length; i++) {
          const length = read(actual, i)
          assert(length !== null && length === cpu(expected, ...samples[i]), 'Uncertified sample or wrong escape at ' + iterationFunction + '/' + i)
          if (length) withPixels++
          for (let j = 0; j < 2 * length; j += 2)
            assert(pixel(actual, j) === pixel(expected, j), 'Wrong ordered pixel at ' + iterationFunction + '/' + i + '/' + j)
          compared++
        }
        if (!Object.keys(overrides).length) assert(withPixels > 2000, 'Expected visible escape trajectories')
      } finally { batch.dispose() }
    }
  } finally { device.destroy() }
  return `${compared} quadratic trajectories matched direct fixed-point without CPU corrections, including four 169-bit retries`
}

// 軌道ごとに照合し、時間で区切る進捗チャンクの Float32 加算順と座標精度を分けて検査する。
async function checkExactDrivenVisits(options) {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  const projection = getBuddhabrotProjection(options.iterationFunction, options.fractalType)
  const gpu = createDeepTrajectory(options, projection)
  const cpu = createDeepTrajectory({ ...options, directOnly: true }, projection)
  const batch = await gpu.prepareGpu(device, () => false)
  const expected = new Int32Array(options.maxIter * 2), actual = new Int32Array(expected.length)
  const key = mixBuddhabrotSampleWord(options.sampleSeed)
  const random = i => {
    const x = mixBuddhabrotSampleWord(i ^ key)
    return [x / 2 ** 32, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 2 ** 32]
  }
  const pixel = (points, i) => points[i] < 0 || points[i + 1] < 0 ? -1 : points[i + 1] * options.width + points[i]
  let proven = 0
  try {
    assert(batch && batch.capacity >= options.samples, 'Missing driven GPU batch')
    const read = await batch.compute(options.samples, random)
    for (let i = 0; i < options.samples; i++) {
      const length = read(actual, i)
      if (length === null) continue
      proven++
      assert(length === cpu(expected, ...random(i)), 'Exact driven escape length mismatch: ' + i)
      for (let step = 0; step < length * 2; step += 2)
        assert(pixel(expected, step) === pixel(actual, step), 'Exact driven visit mismatch: ' + i + '/' + (step / 2))
    }
    assert(proven >= 448, 'Missing certified driven visits')
  } finally {
    batch?.dispose()
    device.destroy()
  }
}

// 参照点は原点で非脱出。各標本が異なる時点で脱出しても軌道長と訪問順を保つ。
async function checkAnalyticDeepTrajectories() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  const options = { ...params, width: 211, height: 239, samples: 256, sampleSeed: spreadSeed(324508264),
    fractalType: 'custom', center: { x: 0, y: 0 } }
  const cases = [
    ['2*z+sin(z)+c', 6, {}, true],
    ['2*z+sin(z)+c', 100, {}, true],
    ['2*z+sin(z)+c', 500, {}, true],
    ['(2+i)*z+0.25*z^3+c', 100, {}, true],
    ['2*z+sin(z)+sin(c)', 100, {}, true],
    ['2*z+(exp(z)-1)+c', 100, { fractalType: 'julia-custom', juliaComponents: 'both' }, true],
    ['2*z+sin(z)+c', 100, { mode: 'antibuddha' }, false],
    ['2*z+sin(z+c)', 100, {}, true],
    ['2*z+sin(z+c)', 500, {}, true],
    ['2*z+z*c+c', 100, {}, true],
    ['2*z+sin(z+c-0.5)-0.25', 100, { center: { x: 0.25, y: 0 }, z0Real: 0.25 }, true],
    ['c+8*z*(z-0.25)+z*sin(z+c-0.5)', 100, { center: { x: 0.25, y: 0 } }, true, 0.05],
    ['2*z+(exp(z+c-0.5)-1)-0.25', 100, {
      center: { x: 0.25, y: 0 }, fractalType: 'julia-custom', juliaComponents: 'both', juliaRe: 0.25,
    }, true],
    ['2*z+sin(z+c)', 100, { samplingRadius: 4, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5 }, false],
    ['2*z+sin(z+c)', 100, { maxIter: 30, mode: 'antibuddha' }, true],
  ]
  for (const expression of ['2*z+sin(z+c)+c', '2*z+sin(z)+0.1*zDelay(n/2)+c', '2*z+z/(1-z)+c',
    '2.0000000000000000001*z+sin(z)+c', '0.5*z+0.1*sin(z)+c', '2*z+sin(z)+0.25+c+n']) {
    assert(!getBuddhabrotAnalyticModel(expression), 'Analytic certificate accepted an unsupported AST: ' + expression)
  }
  for (const expression of ['2*z+sin(z+c)+0.1*zDelay(n/2)', '2*z+(z+c)/(1-z)', '2*z+sin(z+c)+0.25',
    '2.0000000000000000001*z+sin(z+c)', '2*z+sin(z+c+0.25)-0.25', '2*z+sin(z+c+n)']) {
    assert(!getBuddhabrotCenteredAnalyticModel(expression, [[0, 0], [0, 0]]),
      'Centered certificate accepted an unsupported AST: ' + expression)
  }
  const key = mixBuddhabrotSampleWord(options.sampleSeed)
  const random = i => {
    const x = mixBuddhabrotSampleWord(i ^ key)
    return [x / 2 ** 32, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 2 ** 32]
  }
  const pixel = (buf, i) => buf[i] < 0 || buf[i + 1] < 0 ? -1 : buf[i + 1] * options.width + buf[i]
  try {
    for (const [iterationFunction, power, overrides, hasPixels, minimum = 0.8] of cases) {
      const p = Math.ceil(power * Math.log2(10)) + 68
      const fixed = bigInt => ({ bigInt: String(bigInt), scale: p })
      const center = overrides.center ?? options.center
      const fixedView = { center: [fromNumber(center.x, p).toJSON(), fromNumber(center.y, p).toJSON()],
        zoom: fixed(10n ** BigInt(power) << BigInt(p)) }
      const scene = { ...options, maxIter: power >= 350 ? 1600 : 640, zoom: 10 ** power,
        fixedView, iterationFunction, ...overrides }
      const projection = getBuddhabrotProjection(iterationFunction, scene.fractalType)
      const cpu = createDeepTrajectory({ ...scene, directOnly: true }, projection)
      const gpu = await createDeepTrajectory(scene, projection).prepareGpu(device, () => false)
      assert(gpu?.sparse, 'Analytic GPU preparation fell back for ' + iterationFunction)
      const a = new Int32Array((scene.maxIter + 1) * 2), b = new Int32Array(a.length)
      try {
        const actual = await gpu.compute(scene.samples, random)
        let certified = 0, visits = 0, offscreen = 0, rejected = 0
        for (let i = 0; i < scene.samples; i++) {
          const n = actual(b, i)
          if (n === null) continue
          certified++
          const [x, y] = random(i)
          const distance = scene.samplingRadius ? scene.samplingRadius * Math.sqrt(x) : 0
          const angle = 2 * Math.PI * y
          assert(n === cpu(a, x, y, distance * Math.cos(angle), -distance * Math.sin(angle)),
            'Analytic GPU escape length differs: ' + iterationFunction + '/' + i)
          const saved = visits
          for (let j = 0; j < 2 * n; j += 2) {
            assert(pixel(a, j) === pixel(b, j), 'Analytic GPU visit differs: ' + iterationFunction + '/' + i + '/' + j)
            if (pixel(b, j) >= 0) visits++
          }
          if (n === 0) rejected++
          else if (visits === saved) offscreen++
        }
        if (scene.samplingRadius) assert(offscreen > 0 && rejected > 0,
          'Disk should certify both rejected and offscreen trajectories')
        assert(certified > scene.samples * minimum && Boolean(visits) === hasPixels,
          'Missing certified analytic trajectories: ' + iterationFunction + '/' + power + '/' + certified)
      } finally { gpu.dispose() }
    }
  } finally { device.destroy() }
  return cases.length + ' nonlinear GPU and fixed-point CPU comparisons, through 10^500, including shifted anchors, disk, Julia and Anti'
}

// 深い高次駆動では、同じ画素に数十回留まってから別の画素へ向かう。全訪問を元の反復順で照合する。
async function checkLongVisibleDeepTrajectories() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  const options = { ...params, width: 377, height: 440, samples: 256, sampleSeed: spreadSeed(324508264),
    fractalType: 'custom', center: { x: 0, y: 0 } }
  const cases = [
    ['4*z+c^2', 20, { maxIter: 320 }, 0.8],
    ['2*z+(z+c-0.5)^3-0.25', 15, { center: { x: 0.25, y: 0 }, z0Real: 0.25, maxIter: 256 }, 0.4],
    ['3*z+0.25*(z+c)^3', 15, { maxIter: 256 }, 0.8],
    ['2*z+(z+c)^3', 15, { maxIter: 25, mode: 'antibuddha' }, 0.9],
    ['(2+i)*z+0.5*(z+c)^3', 15, { maxIter: 256 }, 0.7],
    ['2*z+(exp(z+c)-1-(z+c))', 10, { maxIter: 256 }, 0.5],
    ['2*z+(exp(z+c)-(1+(z+c)))', 15, { maxIter: 256 }, 0.7],
  ]
  const key = mixBuddhabrotSampleWord(options.sampleSeed)
  const random = i => {
    const x = mixBuddhabrotSampleWord(i ^ key)
    return [x / 2 ** 32, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 2 ** 32]
  }
  function sceneFor(iterationFunction, power, overrides) {
    const center = overrides.center ?? options.center
    const p = Math.ceil(power * Math.log2(10)) + 68
    return { ...options, ...overrides, iterationFunction, zoom: 10 ** power, fixedView: {
      center: [fromNumber(center.x, p).toJSON(), fromNumber(center.y, p).toJSON()],
      zoom: { bigInt: String(10n ** BigInt(power) << BigInt(p)), scale: p },
    } }
  }
  const pixel = (buf, k) => buf[2*k] < 0 || buf[2*k + 1] < 0 ? -1 : buf[2*k + 1]*options.width + buf[2*k]
  try {
    for (const [expression, power, overrides, minimum] of cases) {
      const scene = sceneFor(expression, power, overrides)
      const projection = getBuddhabrotProjection(expression, scene.fractalType)
      const cpu = createDeepTrajectory({ ...scene, directOnly: true }, projection)
      const gpu = await createDeepTrajectory(scene, projection).prepareGpu(device, () => false)
      assert(gpu?.sparse >= scene.maxIter, 'Missing long-visible GPU batch')
      const a = new Int32Array((scene.maxIter + 1) * 2), b = new Int32Array(a.length), c = new Int32Array(a.length)
      const visible = new Uint32Array(gpu.sparse + 1)
      try {
        const read = await gpu.compute(scene.samples, random)
        let certified = 0, long = 0, manyRuns = 0
        for (let i = 0; i < scene.samples; i++) {
          const n = read(b, i)
          if (n === null) continue
          certified++
          assert(n === cpu(a, ...random(i)) && n === read(c, i, visible), 'High-order orbit length differs')
          if (n === 0) continue
          let shown = 0, runs = 0, previous = -1, previousStep = -2
          for (let j = 0; j < n; j++) {
            const p = pixel(a, j)
            assert(p === pixel(b, j), 'High-order complete visit differs: ' + expression + '/' + i + '/' + j)
            if (p >= 0) {
              assert(visible[++shown] === j && pixel(c, j) === p, 'Compressed visit order differs')
              if (previous !== p || previousStep !== j - 1) runs++
              previous = p
              previousStep = j
            }
          }
          assert(shown === visible[0], 'Compressed visit count differs')
          if (shown > 8) long++
          if (runs > 16) manyRuns++
        }
        assert(certified > scene.samples * minimum && long > 0, 'Missing high-order or long visible GPU visits: ' + expression)
        if (expression.startsWith('(2+i)')) assert(manyRuns > 0, 'Alternating central pixels were not compressed')
      } finally { gpu.dispose() }
    }
    // 零参照の履歴式では、極小の c³ が f32 で消えても後に固定小数点軌道が脱出する。
    for (const mode of ['buddha', 'antibuddha']) {
      const expression = '2*z+(z+c)^3+zDelay(n/2)'
      const scene = sceneFor(expression, 15, { mode, height: 439, maxIter: 256 })
      const projection = getBuddhabrotProjection(expression, scene.fractalType)
      const trace = createDeepTrajectory(scene, projection)
      assert(await trace.prepareGpu(device, () => false) === null, 'Uncertified zero-reference history accepted')
      const cpu = createDeepTrajectory({ ...scene, directOnly: true }, projection)
      const a = new Int32Array((scene.maxIter + 1)*2), b = new Int32Array(a.length)
      for (let i = 0; i < 32; i++) {
        const n = cpu(a, ...random(i))
        assert(trace(b, ...random(i)) === n && a.subarray(0, 2*n).every((v, j) => v === b[j]), 'History fallback differs')
      }
    }
  } finally { device.destroy() }
  return cases.length + ' high-order/long visible GPU comparisons preserve full and sparse visit order; 2 zero-reference history fallbacks'
}

// 任意中心への移動で固定点の条件を外れても、標本ごとの脱出と可視訪問が一致する。
async function checkNonfixedPolynomialTrajectories() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  const options = { ...params, width: 377, height: 440, samples: 256, sampleSeed: spreadSeed(324508264),
    fractalType: 'custom', center: { x: 0, y: 0 } }
  const cases = [
    ['2*z+z*c+c', 21, { maxIter: 640 }, 0.9],
    ['2*z+z*c+c', 500, { maxIter: 2000 }, 0.9],
    ['2.3*z+0.17*z^3+c', 100, { maxIter: 640 }, 0.7],
    ['2*z-c+0.25*(z-c)^3', 100, { maxIter: 640, julia: true }, 0.45],
    ['2*z-c+0.25*(z-c)^3', 350, { maxIter: 1600, julia: true }, 0.4],
    ['2*z-c+0.25*(z-c)^3', 100, { maxIter: 25, julia: true, mode: 'antibuddha' }, 0.9],
    ['2*z+sin(z+c)', 100, { maxIter: 640 }, 0.9],
    ['2*z+sin(z+c)', 500, { maxIter: 1600 }, 0.9],
    ['2*z+exp(z+c)-1', 100, { maxIter: 640 }, 0.9],
    ['2*z-c+sin(z+c)-sin(2*c)', 100, { maxIter: 640, julia: true }, 0.9],
    ['2*z-c+exp(z)-exp(c)', 100, { maxIter: 640, julia: true }, 0.9],
    ['2*z-c+0.5*(cosh(z+c)-cosh(2*c))', 100, { maxIter: 640, julia: true }, 0.65],
  ]
  for (const expression of ['2*z+z/(1-c)', '2*z+sin(z+c)', '2*z+c+n', '2*z+zDelay(n/2)+c',
    'converge(z+c, z/2, z, 1e-4)'])
    assert(!getBuddhabrotPolynomialModel(expression, [0,0], [0,0], 1e-30, 4),
      'Unsupported nonfixed certificate: ' + expression)
  for (const expression of ['2*z+sin(z)/(1-c)', '2*z+sin(z+c+n)', '2*z+sin(zDelay(n/2))+c',
    'converge(z+c, sin(z), z, 1e-4)'])
    assert(!getBuddhabrotShiftedAnalyticModel(expression, [0,0], [0,0], 1e-30, 4),
      'Unsupported nonfixed analytic certificate: ' + expression)
  const key = mixBuddhabrotSampleWord(options.sampleSeed)
  const random = i => {
    const x = mixBuddhabrotSampleWord(i ^ key)
    return [x / 2 ** 32, mixBuddhabrotSampleWord(key ^ x ^ 0x9e3779b9) / 2 ** 32]
  }
  const pixel = (buf, j) => buf[2*j] < 0 || buf[2*j + 1] < 0 ? -1 : buf[2*j+1]*options.width + buf[2*j]
  try {
    for (const [iterationFunction, power, overrides, minimum] of cases) {
      const p = Math.ceil(power * Math.log2(10)) + 68
      const unit = 1n << BigInt(p), zoom = 10n ** BigInt(power)
      const fixed = value => ({ bigInt: String(value), scale: p })
      const center = overrides.julia ? { x: 0.3141592653589793, y: -0.123456789 } : options.center
      const [x, y] = [fromNumber(center.x, p), fromNumber(center.y, p)].map(v => v.bigInt)
      const fixedView = { center: [fixed(x + unit/(3n*zoom)), fixed(y - unit/(7n*zoom))], zoom: fixed(zoom*unit) }
      const scene = { ...options, ...overrides, fixedView, iterationFunction, center, zoom: 10 ** power }
      if (overrides.julia) Object.assign(scene, {
        fractalType: 'julia-custom', juliaComponents: 'both', juliaFixed: [fixed(x), fixed(y)],
      })
      const projection = getBuddhabrotProjection(iterationFunction, scene.fractalType)
      const cpu = createDeepTrajectory({ ...scene, directOnly: true }, projection)
      const gpu = await createDeepTrajectory(scene, projection).prepareGpu(device, () => false)
      assert(gpu?.sparse, 'Nonfixed polynomial/analytic GPU missing: ' + iterationFunction)
      const a = new Int32Array((scene.maxIter + 1)*2), b = new Int32Array(a.length)
      try {
        const actual = await gpu.compute(scene.samples, random)
        let certified = 0, pixels = 0
        for (let i = 0; i < scene.samples; i++) {
          const n = actual(b, i)
          if (n === null) continue
          certified++
          assert(n === cpu(a, ...random(i)), 'Nonfixed escape length differs: ' + iterationFunction + '/' + i)
          for (let j = 0; j < n; j++) {
            const v = pixel(a, j)
            assert(v === pixel(b, j), 'Nonfixed visit differs: ' + iterationFunction + '/' + i + '/' + j)
            if (v >= 0) pixels++
          }
        }
        assert(certified > scene.samples*minimum && pixels > 0, 'Missing nonfixed GPU trajectories: ' + iterationFunction)
      } finally { gpu.dispose() }
    }
    // 主画面が浅く固定 c だけ丸められた場合は、中心の移動が画角より大きい。従来の共有軌道を選ぶ。
    const expression = '2*z-c+0.25*(z-c)^3'
    const unit = 1n << 416n, lowUnit = 1n << 64n, zoom = 10n ** 100n
    const pair = u => [3141592653589793n*u/10n**16n, -123456789n*u/10n**9n]
    const [x, y] = pair(unit), fixed = (n, scale = 416) => ({ bigInt: String(n), scale })
    const scene = { ...options, iterationFunction: expression, maxIter: 640, fractalType: 'julia-custom',
      juliaComponents: 'both', juliaFixed: pair(lowUnit).map(v => fixed(v, 64)), zoom: 1e100,
      fixedView: { center: [fixed(x + unit/(3n*zoom)), fixed(y - unit/(7n*zoom))], zoom: fixed(zoom*unit) } }
    const projection = getBuddhabrotProjection(expression, scene.fractalType)
    const cpu = createDeepTrajectory({ ...scene, directOnly: true }, projection)
    const gpu = await createDeepTrajectory(scene, projection).prepareGpu(device, () => false)
    assert(gpu && !gpu.sparse, 'Large center drift should use the existing reference path')
    try {
      const read = await gpu.compute(32, random)
      const a = new Int32Array((scene.maxIter+1)*2), b = new Int32Array(a.length)
      let certified = 0
      for (let i = 0; i < 32; i++) {
        const n = read(b, i)
        if (n === null) continue
        certified++
        assert(n === cpu(a, ...random(i)), 'Large drift fallback differs')
        for (let j = 0; j < n; j++) assert(pixel(a, j) === pixel(b, j), 'Large drift fallback visit differs')
      }
      assert(certified > 24, 'Large drift reference lost the fast path')
    } finally { gpu.dispose() }
  } finally { device.destroy() }
  return cases.length + ' nonfixed polynomial/analytic GPU and direct fixed-point comparisons, including Julia and 10^500; large drift retains legacy GPU'
}

// 移動する参照、除算、非零特殊項、履歴の指数分離を独立の固定小数点CPUと照合する。
async function checkMovingReferenceTrajectories() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  const cases = [
    ['z^3+c', 21, {x:0.7,y:-0.21}, 256],
    ['z^3+c', 500, {x:0.7,y:-0.21}, 256],
    ['2*z+sin(z)+c', 350, {x:0.3,y:-0.12}, 256],
    ['2*z+sin(z/(2+z))+c', 350, {x:0.3,y:-0.12}, 256],
    ['z/(2+z)+c', 350, {x:0.7,y:-0.21}, 128, {mode:'antibuddha'}],
    ['0.5*z+c+0.25*zDelay(n/2)', 350, {x:0.7,y:-0.21}, 128, {mode:'antibuddha'}],
    ['0.5*z+c+0.25*zDelay(2)', 350, {x:0,y:0}, 128, {mode:'antibuddha'}],
    ['2*z+c+0.25*zDelay(2)', 100, {x:0,y:0}, 640],
    ['2*z+c+0.25*zDelay(2)', 500, {x:0,y:0}, 2000],
    ['2*z+z^2+0.00001*zeta(c+2)', 350, {x:0.0001,y:0}, 64, {fractalType:'julia-custom'}],
    ['2*z+z^2+0.00001*c!', 350, {x:0.0001,y:0}, 64, {fractalType:'julia-custom'}],
  ]
  const key=mixBuddhabrotSampleWord(0x12579368)
  const random=i=>{
    const x=mixBuddhabrotSampleWord(i^key)
    return [x/2**32,mixBuddhabrotSampleWord(key^x^0x9e3779b9)/2**32]
  }
  try {
    for(const [iterationFunction,power,center,maxIter,extra] of cases) {
      const scale=Math.ceil(power*Math.log2(10))+68, unit=1n<<BigInt(scale)
      const centerFixed=[fromNumber(center.x,scale).toJSON(),fromNumber(center.y,scale).toJSON()]
      const fixedView={center:centerFixed,zoom:{bigInt:String(10n**BigInt(power)*unit),scale}}
      const scene={...params,width:377,height:440,samples:128,fractalType:'custom',center,iterationFunction,
        maxIter,zoom:10**power,fixedView,...extra}
      if(scene.fractalType==='julia-custom') {
        scene.juliaFixed=centerFixed;scene.juliaComponents='both'
      }
      const projection=getBuddhabrotProjection(iterationFunction,scene.fractalType)
      const cpu=createDeepTrajectory({...scene,directOnly:true},projection)
      const gpu=await createDeepTrajectory(scene,projection).prepareGpu(device,()=>false)
      assert(gpu,'Missing moving-reference GPU: '+iterationFunction)
      try {
        const result=await gpu.compute(scene.samples,random)
        const a=new Int32Array(2*(maxIter+1)), b=new Int32Array(a.length)
        const pixel=(buf,j)=>buf[2*j]<0||buf[2*j+1]<0?-1:buf[2*j+1]*scene.width+buf[2*j]
        let certified=0, visible=0
        for(let i=0;i<scene.samples;i++) {
          const got=result(b,i)
          if(got===null)continue
          certified++
          assert(got===cpu(a,...random(i)),'Moving-reference length differs: '+iterationFunction)
          for(let j=0;j<got;j++) {
            const p=pixel(a,j)
            assert(p===pixel(b,j),'Moving-reference visit differs: '+iterationFunction+'/'+i+'/'+j)
            if(p>=0)visible++
          }
        }
        assert(certified>0.8*scene.samples&&visible>0,'Moving-reference coverage: '+iterationFunction)
      } finally {gpu.dispose()}
    }
  } finally {device.destroy()}
  return cases.length+' moving-reference/history/division/invariant special GPU/CPU comparisons'
}

// 中心の参照では脱出しないが標本ごとに脱出する式を、CPU の固定小数点軌道と照合する。
async function checkScaledLinearWorker() {
  const cases = [
    { name: 'Expanding at 10^45', power: 45, iterationFunction: '4*z+c' },
    { name: 'Expanding at 10^100', power: 100, iterationFunction: '4*z+c' },
    { name: 'Beyond Number range', power: 350, iterationFunction: '4*z+c' },
    { name: 'Rotating coefficients', power: 100, iterationFunction: '(2+i)*z+0.75*c' },
    { name: 'Independent components', power: 100, iterationFunction: '3*Re(z)+2*i*Im(z)+0.5*c' },
    { name: 'Conjugate partial Julia', power: 100, iterationFunction: '3.5*conj(z)+c',
      fractalType: 'julia-custom', juliaComponents: 'real', juliaIm: 0.32 },
    { name: 'Circular Initial View', power: 100, iterationFunction: '4*z+c',
      samplingCenter: { x: 0, y: 0 }, samplingRadius: 4, samplingZoom: 0.5, visible: false },
    { name: 'Anti-Buddhabrot before escape', power: 100, iterationFunction: '2*z+c',
      maxIter: 32, mode: 'antibuddha' },
    { name: 'Nonlinear parameter at 10^45', power: 45, iterationFunction: '2*z+sin(c)' },
    { name: 'Nonlinear parameter at 10^100', power: 100, iterationFunction: '2*z+sin(c)' },
    { name: 'Nonlinear parameter beyond Number range', power: 350, iterationFunction: '2*z+sin(c)', maxIter: 1500, checkVisits: true },
    { name: 'Rotating exponential parameter', power: 100, iterationFunction: '(2+i)*z+(exp(c)-1)' },
    { name: 'Nonlinear parameter, Anti', power: 100, iterationFunction: '2*z+sin(c)', mode: 'antibuddha', maxIter: 32 },
    { name: 'Nonlinear parameter sampled by disk', power: 100, iterationFunction: '2*z+sin(c)', visible: false,
      samplingCenter: { x: 0, y: 0 }, samplingRadius: 4, samplingZoom: 0.5 },
    { name: 'Nonzero Julia anchor', power: 100, iterationFunction: '2*z-c', center: { x: 0.25, y: 0 },
      fractalType: 'julia-custom', juliaComponents: 'real', juliaRe: 0.25, juliaIm: 0.32 },
    { name: 'Exact first visit at translated nonzero anchor', power: 100, iterationFunction: '2*z+c+0.125',
      center: { x: 0.25, y: 0 } },
  ]
  for (const { name, power, visible = true, checkVisits = false, ...spec } of cases) {
    const scale = Math.ceil(power * Math.log2(10)) + 64
    const fixed = bigInt => ({ bigInt: String(bigInt), scale })
    const center = spec.center ?? { x: 0, y: 0 }
    const fixedView = { center: [fromNumber(center.x, scale).toJSON(), fromNumber(center.y, scale).toJSON()],
      zoom: fixed(10n ** BigInt(power) << BigInt(scale)) }
    const options = { ...params, fixedView, width: 53, height: 37, center, zoom: 10 ** power,
      samples: 512, sampleSeed: spreadSeed(2317), workerCount: 1, maxIter: 640, fractalType: 'custom', ...spec }
    const runner = new BuddhabrotRunner(options)
    const render = async gpu => {
      const done = new Promise(resolve => { runner.onComplete = resolve })
      await runner.start({ ...options, gpu })
      await done
      const rgba = new Uint8ClampedArray(options.width * options.height * 4)
      mapBuddhabrotFrame(...channels(runner), rgba, 1, 1.5)
      return [...channels(runner).map(channel => channel.slice()), rgba]
    }
    try {
      const expected = await render(false), actual = await render(true)
      assert(runner.deepGpuSamples >= 448, 'Scaled GPU did not certify samples: ' + name + ' (' + runner.deepGpuSamples + ')')
      if (visible) assert(expected.slice(0, 3).some(channel => channel.some(Boolean)),
        'Missing visible reference density: ' + name)
      if (checkVisits) await checkExactDrivenVisits(options)
      const matchesDensity = expected.slice(0, 3).every((buffer, ch) => buffer.every((v, i) => {
        const next = actual[ch][i]
        // 遅い CPU だけが途中チャンクを出す場合、Float32 の加算の結合順が異なる。
        return v === next || (checkVisits && Math.abs(v - next) <= Math.max(v, next) * 2 ** -23)
      }))
      assert(matchesDensity && expected[3].every((v, i) => v === actual[3][i]),
        'Scaled linear density or RGBA mismatch: ' + name)
    } finally { runner.terminate() }
  }
  return '16 exponent-separated linear/parameter GPU/CPU density and RGBA comparisons including nonzero Julia, Anti and Initial View'
}

// GPU の短軌道融合結果を、workgroup 上限で分割する全軌道の直接計算と比較する。
async function checkFusedTrajectories() {
  const adapter = await navigator.gpu?.requestAdapter()
  const device = await adapter.requestDevice()
  const limited = new Proxy(device, { get(target, key) {
    if (key === 'limits') return new Proxy(target.limits, { get(limits, field) {
      return field === 'maxComputeWorkgroupsPerDimension' ? 16 : Reflect.get(limits, field, limits)
    } })
    const value = Reflect.get(target, key, target)
    return typeof value === 'function' ? value.bind(target) : value
  } })
  const render = async (device, scene) => {
    let completed = 0
    const runner = new BuddhabrotWebGPU({
      devicePromise: Promise.resolve(device),
      onProgress: data => { completed += data.delta || 0 },
    })
    device.pushErrorScope('validation')
    await runner.start(scene)
    const error = await device.popErrorScope()
    assert(!error && !runner._cpuRunner && completed === scene.samples, error?.message || 'Wrong seeded sample count')
    const result = channels(runner)
    runner.stop()
    return result
  }
  try {
    for (const spec of [
      { iterationFunction: 'z^2+c', maxIter: 33 },
      { fractalType: 'custom', iterationFunction: '0.72*sin(z)+0.4*sin(6*c)+0.1*exp(c)+c', maxIter: 256 },
      { fractalType: 'custom', iterationFunction: '0.72*z+0.1*zDelay(2)+c' },
      { fractalType: 'julia-custom', juliaComponents: 'real', juliaRe: -0.58, iterationFunction: 'conj(z)^2+c' },
      { fractalType: 'custom', iterationFunction: 'z*z+c*i' },
      { mode: 'antibuddha', iterationFunction: 'z^2+i*c', buddhaBandMode: 'perPoint' },
    ]) {
      const scene = { ...params, width: 53, height: 37, samples: 71_253, reusePipelines: true, ...spec }
      const [fused, direct] = [await render(device, scene), await render(limited, scene)]
      assert(direct.some(values => values.some(v => v > 0)), 'Missing visible density: ' + spec.iterationFunction)
      assert(fused.every((values, ch) => values.every((v, i) => v === direct[ch][i])),
        'Short/long trajectory density mismatch: ' + spec.iterationFunction)
    }
  } finally { device.destroy() }
  return 'fused trajectories match seeded unpartitioned GPU density for both modes, Julia, history and transcendental orbits'
}

// 固定シードで通常GPUと減速GPUの密度・画像・完了標本数を比較する。減速設定は画質を変更しない。
async function checkSteppedPlayback() {
  const device = await (await navigator.gpu.requestAdapter()).requestDevice()
  let checked = 0
  try {
    for (const spec of [
      { iterationFunction: 'z^2+c' },
      { fractalType: 'custom', iterationFunction: 'z*z*z-0.36*z+c', palette: { ...params.palette, gradient: true } },
      { fractalType: 'custom', iterationFunction: '0.72*z+0.1*zDelay(2)+c', mode: 'antibuddha' },
      { fractalType: 'custom', iterationFunction: '0.72*sin(z)+0.1*exp(c)+c', buddhaBandMode: 'perPoint' },
      { fractalType: 'julia-custom', juliaComponents: 'real', juliaRe: -0.58, iterationFunction: 'conj(z)^2+c' },
      { mode: 'antibuddha', iterationFunction: 'z^2+i*c', buddhaBandMode: 'perPoint' },
    ]) {
      const scene = { ...params, width: 53, height: 37, samples: 149, maxIter: 48, ...spec }
      const render = async ({ stepped, changes }) => {
        let completed = 0, visible = 0, failed
        const runner = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
        try {
          runner.onProgress = data => {
            completed += data.delta || 0
            failed ||= data.cpuFallback
          }
          runner.onComplete = data => { failed ||= data.error }
          runner.onChunk = chunk => {
            if (chunk.presentationId === undefined) return
            visible++
            const limit = changes && visible > 2 ? 2 : 8
            assert(chunk.x === 0 && chunk.y === 0 && chunk.indices.length <= limit,
              'A step exceeded the number of active trajectories')
            if (changes && visible === 2) runner.setRenderPointBatchSize(2)
            if (changes && visible === 5) runner.setRenderSpeed(0)
          }
          await runner.start({ ...scene, renderDelay: stepped ? 1 : 0, renderPointBatchSize: 8 })
          assert(!failed && completed === scene.samples, 'Stepped GPU used CPU or lost samples')
          assert(visible >= (stepped ? 1 : 0) && (stepped || visible === 0), 'Incorrect stepped preview state')
          const rgba = new Uint8ClampedArray(scene.width * scene.height * 4)
          mapBuddhabrotFrame(...channels(runner), rgba, 1, 1.5)
          return [...channels(runner), rgba]
        } finally { runner.dispose() }
      }
      const expected = await render({ stepped: false })
      for (const changes of [false, true]) {
        const actual = await render({ stepped: true, changes })
        assert(expected.every((buffer, channel) => buffer.every((value, index) => value === actual[channel][index])),
          'Stepped WebGPU changed fixed-seed density or RGBA: ' + spec.iterationFunction)
        checked++
      }
    }

    const stopped = new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) })
    try {
      let frames = 0, completed = 0, partial, abort
      stopped.onProgress = data => { completed += data.delta || 0 }
      stopped.onChunk = chunk => {
        assert(chunk.presentationId !== undefined, 'Unexpected full-speed frame')
        if (++frames === 3) {
          partial = channels(stopped).map(values => values.slice())
          stopped.stop()
        }
      }
      stopped.onComplete = result => { abort = result.aborted }
      await stopped.start({ ...params, width: 53, height: 37, maxIter: 48, samples: Infinity,
        continuous: true, renderDelay: 24, renderPointBatchSize: 3 })
      assert(abort && frames === 3 && completed > 0, 'Continuous Stop did not cancel pending presentation')
      assert(partial.every((values, ch) => values.every((value, i) => channels(stopped)[ch][i] === value)),
        'Continuous Stop altered the presented density')
    } finally { stopped.dispose() }
  } finally { device.destroy() }
  return `${checked} fixed-seed GPU density and RGBA comparisons for stepped playback and speed changes; Continuous Stop preserves density`
}

// どの軌道も数反復で閉じる式では、丸めだけで脱出した軌道を密度に入れない。閉じるまでの 2 反復の密度から正解が決まる。
async function checkClosedOrbits() {
  const adapter = await navigator.gpu?.requestAdapter(), device = await adapter.requestDevice()
  const fixed = value => fromNumber(value, 100).withScale(140).toJSON()
  const wide = { center: { x: 0.013, y: 0.007 }, zoom: 0.5, samplingCenter: { x: 0, y: 0 }, samplingZoom: 0.5, samplingRadius: 4, samples: 1000 }
  // |c| の大きい所では、固定小数点でも約 200 反復で周期から外れる。
  const deep = { center: { x: -3.1, y: 0.4 }, zoom: 1e13, fixedView: { center: [fixed(-3.1), fixed(0.4)], zoom: fixed(1e13) }, samples: 500 }
  let checked = 0
  try {
    for (const [iterationFunction, z0Real] of [['c/z^(c/z)', 1], ['z*z/c*c', 1], ['z*z+z/c', -1]])
      for (const [place, view] of Object.entries({ wide, deep })) for (const mode of ['buddha', 'antibuddha']) for (const gpu of [true, false]) {
        const scene = { ...params, ...view, width: 96, height: 64, iterationFunction, z0Real, z0Imag: 0, z0Components: 'both', fractalType: 'custom', mode, gpu,
          buddhaBandMode: 'perPoint', palette: { bands: [{ color: [1, 1, 1], ratio: 1 }] } }
        const render = async (maxIter, gpu) => {
          const runner = gpu ? new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) }) : new BuddhabrotRunner({ ...scene, workerCount: 2 })
          try {
            const done = new Promise(resolve => { runner.onComplete = resolve })
            await runner.start({ ...scene, gpu, maxIter })
            assert(!(await done)?.error, 'Closed orbits failed')
            return runner.densityR.slice()
          } finally { gpu ? runner.dispose() : runner.terminate() }
        }
        const name = `${iterationFunction} ${place} ${mode} ${gpu ? 'GPU' : 'CPU'}`, long = await render(1000, gpu)
        // 深い画角の閉じる軌道は、GPU を指定しても CPU で求める。GPU の密度は 1/1024 刻みなので、基準も CPU にそろえる。
        const short = await render(2, gpu && place === 'wide')
        const factor = mode === 'buddha' ? 1 : 500, total = short.reduce((sum, v) => sum + factor * v, 0)
        const off = long.reduce((sum, v, i) => sum + Math.abs(v - factor * short[i]), 0)
        assert(off <= 1e-3 * total, `${name}: density differs by ${off} of ${total}`)
        if (mode === 'antibuddha' && (place === 'wide' || iterationFunction === 'c/z^(c/z)')) assert(total > 0, name + ': empty density')
        checked++
      }
    // まとめて加えた色の合計を、一点ずつ描く低速再生と比べる。反復の上限が偶数でも奇数でも、色の帯の境目をまたいでも変わらない。
    for (const gpu of [true, false]) for (const maxIter of [40, 101]) for (const gradient of [true, false]) for (const buddhaBandMode of ['perPoint', 'perTrajectory']) {
      const scene = { ...params, ...wide, width: 48, height: 32, iterationFunction: 'c/z^(c/z)', z0Real: 1, z0Imag: 0, z0Components: 'both', fractalType: 'custom',
        mode: 'antibuddha', gpu, buddhaBandMode, palette: { ...params.palette, gradient }, samples: 24, maxIter, renderPointBatchSize: 24 }
      const [fast, slow] = [[], []]
      for (const [renderDelay, result] of [[0, fast], [1, slow]]) {
        const runner = gpu ? new BuddhabrotWebGPU({ devicePromise: Promise.resolve(device) }) : new BuddhabrotRunner({ ...scene, workerCount: 1 })
        try {
          const done = new Promise(resolve => { runner.onComplete = resolve })
          await runner.start({ ...scene, renderDelay })
          assert(!(await done)?.error, 'Closed orbit colors failed')
          result.push(...channels(runner).flatMap(values => [...values]))
        } finally { gpu ? runner.dispose() : runner.terminate() }
      }
      const total = slow.reduce((sum, v) => sum + v, 0), off = slow.reduce((sum, v, i) => sum + Math.abs(v - fast[i]), 0)
      assert(total > 0 && off <= (gpu ? 0 : 1e-5 * total), `closed colors ${gpu} ${maxIter} ${gradient} ${buddhaBandMode}: ${off} of ${total}`)
      checked++
    }
  } finally { device.destroy() }
  return `${checked} closed-orbit densities`
}

// 通常は実UI/停止/表示間隔、代表的な深部GPUと精度境界を検証する。
// モデルを横断する全オラクルは case=all、個別群は名前で再実行できる。
const groups = {
  preview: run, app: checkAppDisplay, deep: checkDeepWorker, quadratic: checkFixedQuadraticWorker,
  tiers: checkQuadraticPrecisionTiers, analytic: checkAnalyticDeepTrajectories, long: checkLongVisibleDeepTrajectories,
  polynomial: checkNonfixedPolynomialTrajectories, moving: checkMovingReferenceTrajectories,
  linear: checkScaledLinearWorker, fused: checkFusedTrajectories, stepped: checkSteppedPlayback, closed: checkClosedOrbits,
}
const requested = new URLSearchParams(location.search).get('case') || 'smoke'
try {
  const selected = requested === 'all' ? Object.keys(groups) : requested === 'smoke' ?
    ['preview', 'app', 'deep', 'quadratic', 'stepped', 'closed'] : requested.split(',')
  if (selected.some(name => !groups[name])) throw Error('Unknown test group: ' + requested)
  const reports = []
  for (const name of selected) reports.push(await groups[name]())
  document.querySelector('#result').textContent = 'PASS: ' + selected.join(', ') + '\n' + reports.join('; ')
} catch (error) { document.querySelector('#result').textContent = `FAIL: ${error.stack || error}` }
