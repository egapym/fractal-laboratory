import { BuddhabrotRunner } from '../buddhabrot.mjs'
import { BuddhabrotWebGPU } from '../buddhabrotWebGPU.mjs'
import { getBuddhaPalette } from '../buddhaPalettes.mjs'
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
    // 個別のヒストグラムは収まるが Float32 の一括読み戻しは上限を超える条件で、同じ GPU の整数バッファ6本による読み戻しを選ぶ。
    return fallback && key === 'maxStorageBufferBindingSize'
      ? params.width * params.height * 4 : Reflect.get(target, key, target)
  } })
  return new Proxy(device, { get(target, key) {
    if (key === 'queue') return queue
    if (key === 'limits') return limits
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
  doc.getElementById('buddha-iterations').value = '1000000000'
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
  } finally { context.drawImage = draw }
  return 'app canvas updates during finite GPU rendering; completion and Stop retain image and restore View'
}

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
    const options = { ...params, width: 16, height: 12, samples: 256, sampleSeed: 79, maxIter: rejected ? 128 : 3,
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

try { document.querySelector('#result').textContent = `${await run()}; ${await checkAppDisplay()}; ${await checkDeepWorker()}; ${await checkFusedTrajectories()}` }
catch (error) { document.querySelector('#result').textContent = `FAIL: ${error.stack || error}` }
